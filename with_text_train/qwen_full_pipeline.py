#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import logging
import os
import re
import gc
import sys
import time
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
import psutil
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    Qwen2_5_VLModel,
    Qwen2_5_VLForConditionalGeneration,
)

# -----------------------------
# Utilities: OOM guards & vision info
# -----------------------------

def _is_oom_error(e: Exception) -> bool:
    msg = str(e).lower()
    return ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg) or ("cublas status alloc failed" in msg)

def _recover_after_oom(use_cuda: bool):
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try: torch.cuda.ipc_collect()
        except Exception: pass
    gc.collect()

def _try_import_qwen_utils():
    try:
        from qwen_vl_utils import process_vision_info  # type: ignore
        return process_vision_info
    except Exception:
        # Minimal fallback for local images only.
        def _fallback(messages):
            image_inputs = []
            for m in messages:
                for c in m.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "image":
                        img = c.get("image")
                        if isinstance(img, Image.Image):
                            image_inputs.append(img)
                        else:
                            im = Image.open(img).convert("RGB")
                            image_inputs.append(im)
            return image_inputs, None
        return _fallback

process_vision_info = _try_import_qwen_utils()

# -----------------------------
# Dataset Adapters (double-checked)
# -----------------------------

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class DatasetAdapter:
    @staticmethod
    def load_dataset(path: str) -> List[dict]:
        _, ext = os.path.splitext(path.lower())
        if ext == ".jsonl":
            rows = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        rows.append(json.loads(s))
            return rows
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_image_path(self, item: dict, image_dir: str) -> str:
        raise NotImplementedError
    def get_instruction(self, item: dict) -> str:
        raise NotImplementedError
    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        raise NotImplementedError
    def get_item_id(self, item: dict) -> str:
        raise NotImplementedError

class ScreenSpotAdapter(DatasetAdapter):
    # images under <root>/images/<img_filename>
    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "img_filename" not in item:
            raise KeyError("Dataset item missing 'img_filename'")
        cand1 = os.path.join(image_dir, "images", item["img_filename"])
        cand2 = os.path.join(image_dir, item["img_filename"])
        for c in (cand1, cand2):
            if os.path.exists(c):
                return c
        logger.warning(f"[screenspot] missing image: tried {cand1} and {cand2}")
        return cand1

    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")

    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        bbox = item.get("bbox", None)
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"[screenspot] bbox must be [x,y,w,h], got: {bbox}")
        x, y, w, h = bbox
        if not (w > 0 and h > 0):
            raise ValueError(f"[screenspot] invalid bbox size: {bbox}")
        return [x, y, w, h], "xywh"

    def get_item_id(self, item: dict) -> str:
        return item.get("img_filename", "unknown")

class ScreenSpotV2Adapter(DatasetAdapter):
    @staticmethod
    def load_dataset(path: str) -> List[dict]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # file may be {"samples": [...]} or raw list
        if isinstance(data, dict) and "samples" in data:
            return data["samples"]
        if isinstance(data, list):
            return data
        raise ValueError("screenspot_v2: expected list or {'samples': [...]}")
    def get_image_path(self, item: dict, image_dir: str) -> str:
        fp = item.get("filepath", None)
        if not fp:
            raise KeyError("screenspot_v2 item missing 'filepath'")
        if fp.startswith("data/"):
            cand1 = os.path.join(image_dir, fp[5:])  # assuming image_dir == .../data
            cand2 = os.path.join(image_dir, fp)      # assuming image_dir is parent of data
            for c in (cand1, cand2):
                if os.path.exists(c):
                    return c
            logger.warning(f"[screenspot_v2] missing image: tried {cand1} and {cand2}")
            return cand2
        c = os.path.join(image_dir, fp)
        if not os.path.exists(c):
            logger.warning(f"[screenspot_v2] missing image: {c}")
        return c
    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")
    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        ad = item.get("action_detection", {})
        bbox = ad.get("bounding_box", None)
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"[screenspot_v2] bbox must be ratio_xywh, got: {bbox}")
        return list(bbox), "ratio_xywh"
    def get_item_id(self, item: dict) -> str:
        return item.get("filepath", item.get("_id", {}).get("$oid", "unknown"))

class ScreenSpotProAdapter(DatasetAdapter):
    # images under <root>/images/<img_filename>
    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "img_filename" not in item:
            raise KeyError("screenspot_pro item missing 'img_filename'")
        cand1 = os.path.join(image_dir, "images", item["img_filename"])
        cand2 = os.path.join(image_dir, item["img_filename"])
        for c in (cand1, cand2):
            if os.path.exists(c):
                return c
        logger.warning(f"[screenspot_pro] missing image: tried {cand1} and {cand2}")
        return cand1
    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")
    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        bbox = item.get("bbox", None)
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"[screenspot_pro] bbox must be xyxy, got: {bbox}")
        x1, y1, x2, y2 = bbox
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"[screenspot_pro] invalid bbox: {bbox}")
        return [x1, y1, x2, y2], "xyxy"
    def get_item_id(self, item: dict) -> str:
        return item.get("img_filename", "unknown")

def get_dataset_adapter(dataset_name: str) -> DatasetAdapter:
    adapters = {
        "screenspot": ScreenSpotAdapter,
        "screenspot_v2": ScreenSpotV2Adapter,
        "screenspot_pro": ScreenSpotProAdapter,
    }
    key = dataset_name.lower().replace("-", "_")
    if key not in adapters:
        logger.warning(f"Unknown dataset '{dataset_name}', using ScreenSpot adapter")
        return ScreenSpotAdapter()
    return adapters[key]()

# -----------------------------
# Geometry / parsing helpers
# -----------------------------

def convert_bbox_format(bbox: List[float], from_format: str, to_format: str,
                        img_width: int, img_height: int) -> List[float]:
    if from_format == to_format:
        return list(bbox)
    # normalize to absolute xyxy
    if from_format == "ratio_xyxy":
        x1, y1, x2, y2 = bbox
        abs_bbox = [x1*img_width, y1*img_height, x2*img_width, y2*img_height]
    elif from_format == "ratio_xywh":
        x, y, w, h = bbox
        abs_bbox = [x*img_width, y*img_height, (x+w)*img_width, (y+h)*img_height]
    elif from_format == "xywh":
        x, y, w, h = bbox
        abs_bbox = [x, y, x+w, y+h]
    elif from_format == "xyxy":
        abs_bbox = list(bbox)
    else:
        raise ValueError(f"Unknown from_format: {from_format}")
    if to_format == "xyxy":
        return abs_bbox
    elif to_format == "xywh":
        x1, y1, x2, y2 = abs_bbox
        return [x1, y1, x2-x1, y2-y1]
    elif to_format == "ratio_xyxy":
        x1, y1, x2, y2 = abs_bbox
        return [x1/img_width, y1/img_height, x2/img_width, y2/img_height]
    elif to_format == "ratio_xywh":
        x1, y1, x2, y2 = abs_bbox
        return [x1/img_width, y1/img_height, (x2-x1)/img_width, (y2-y1)/img_height]
    else:
        raise ValueError(f"Unknown to_format: {to_format}")

def point_in_bbox_xyxy(px: float, py: float, box):
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)

def clamp_to_image(px: float, py: float, W: int, H: int):
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))

def extract_coord(content: str):
    """
    Prefer <answer> ... </answer>. UI-R1: <answer>[{'action':'click','coordinate':[x,y]}]</answer>
    """
    def parse_values_from_text(txt: str):
        m = re.search(r"""["']coordinate["']\s*:\s*\[([^\]]+)\]""", txt)
        if not m:
            p = re.search(r'\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', txt)
            if p:
                return [float(p.group(1)), float(p.group(2))]
            return None
        nums = re.findall(r"[-+]?\d*\.?\d+", m.group(1))
        if not nums: return None
        vals = [float(x) for x in nums]
        return vals[:2] if len(vals) >= 2 else None

    m = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
    vals = parse_values_from_text(m.group(1)) if m else None
    if vals is None:
        vals = parse_values_from_text(content)
    if not vals:
        return {"found": False, "values": [0.0, 0.0]}
    return {"found": True, "values": vals}

# -----------------------------
# Image scaling helpers (MPx buckets come from checkpoint)
# -----------------------------

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True); return p

def get_mpx(width: int, height: int) -> float:
    return (width * height) / 1_000_000.0

def resize_to_mpx(image_path: str, out_dir: str, target_mpx: float,
                  tolerance: float = 0.1) -> Tuple[Optional[str], Tuple[int,int], Tuple[int,int], bool]:
    im = Image.open(image_path).convert("RGB")
    orig_w, orig_h = im.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Invalid image size")
    current_mpx = get_mpx(orig_w, orig_h)
    if abs(current_mpx - target_mpx) / max(current_mpx, target_mpx) <= tolerance:
        return None, (orig_w, orig_h), (orig_w, orig_h), False
    target_pixels = target_mpx * 1_000_000.0
    current_pixels = orig_w * orig_h
    scale = math.sqrt(max(1e-9, target_pixels / max(1.0, current_pixels)))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resample = Image.BOX if scale < 1.0 else Image.BILINEAR
    im = im.resize((new_w, new_h), resample=resample)
    out_dir = ensure_dir(out_dir)
    base = os.path.basename(image_path)
    root, ext = os.path.splitext(base)
    out_path = os.path.join(out_dir, f"{root}_{target_mpx}mpx{ext}")
    im.save(out_path)
    return out_path, (orig_w, orig_h), (new_w, new_h), True

# -----------------------------
# Selector head (same shapes as training)
# -----------------------------

class QueryAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ln_out = nn.LayerNorm(d_model)
    def forward(self, q: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        qn = self.ln_q(q); xn = self.ln_kv(x)
        x_key_padding = ~mask
        attn_out, _ = self.attn(qn, xn, xn, key_padding_mask=x_key_padding, need_weights=False)
        y = q + attn_out
        y = y + self.ffn(self.ln_out(y))
        return y

class QwenQueryHeadClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, *,
                 d_model: Optional[int], num_queries: int, num_heads: int,
                 dropout: float, mlp_hidden: int, attn_layers: int):
        super().__init__()
        self.use_proj = d_model is not None
        D = d_model if d_model is not None else input_dim
        self.project = nn.Identity() if not self.use_proj else nn.Linear(input_dim, D)
        self.queries = nn.Parameter(torch.randn(num_queries, D) * 0.02)
        self.blocks = nn.ModuleList([QueryAttentionBlock(D, num_heads, dropout) for _ in range(max(1, attn_layers))])
        hid = (max(128, D) if mlp_hidden <= 0 else mlp_hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, num_classes),
        )
    def forward(self, tokens: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        z = self.project(tokens)              # [B, L, D]
        B = z.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D]
        for blk in self.blocks:
            q = blk(q, z, tok_mask)
        per_query_logits = self.head(q)       # [B, Q, C]
        logits = per_query_logits.mean(dim=1) # [B, C]
        return logits

# -----------------------------
# Memory accounting helpers
# -----------------------------

def model_param_bytes(m: nn.Module) -> int:
    total = 0
    for p in m.parameters(recurse=True):
        total += p.numel() * p.element_size()
    for b in m.buffers(recurse=True):
        total += b.numel() * b.element_size()
    return total

def bytes_to_mb(x: Optional[int]) -> Optional[float]:
    if x is None: return None
    return x / (1024.0**2)

# -----------------------------
# Processor guards (disable global downscale)
# -----------------------------

def relax_image_limits(processor):
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    # Make max pixels huge
    for attr in ["max_pixels", "max_image_pixels", "max_num_pixels"]:
        if hasattr(ip, attr):
            try:
                setattr(ip, attr, 10**12)
            except Exception:
                pass
    # Disable dynamic resizing or thumbnails if exposed
    for attr in ["use_thumbnail", "dynamic_image_size", "do_resize", "do_rescale"]:
        if hasattr(ip, attr):
            try:
                # We specifically DON'T turn off patch/grid rounding; just global downsizing.
                if attr in ("use_thumbnail", "dynamic_image_size"):
                    setattr(ip, attr, False)
            except Exception:
                pass

# -----------------------------
# Main runner
# -----------------------------

@dataclass
class SampleMetrics:
    image_id: str
    instruction: str
    success: bool
    dist_to_gt_center_pixels: float
    selector_pred_bucket_mpx: float
    selector_confidence: float
    original_image_size: Tuple[int, int]
    resized_image_size: Tuple[int, int]
    text_input_tokens: int
    text_input_chars: int
    generated_tokens: int
    # stage lat/mem
    fe_embed_latency_s: float
    fe_embed_gpu_mem_MB: Optional[float]
    fe_embed_cpu_mem_MB: Optional[float]
    head_latency_s: float
    head_gpu_mem_MB: Optional[float]
    head_cpu_mem_MB: Optional[float]
    resize_latency_s: float
    vlm_latency_s: float
    vlm_gpu_mem_MB: Optional[float]
    vlm_cpu_mem_MB: Optional[float]
    total_latency_s: float
    # peaks
    total_full_peak_MB: Optional[float]
    est_opt_peak_head_MB: Optional[float]
    est_opt_peak_vlm_MB: Optional[float]
    downscale_violation: bool
    dataset_name: str
    raw_model_output: str
    raw_model_input_text: str
    raw_model_input_image_path: str

def percentile(vals: List[float], p: float) -> float:
    if not vals: return 0.0
    vals = sorted(vals)
    k = (len(vals) - 1) * (p / 100.0)
    f = int(k); c = min(f + 1, len(vals) - 1)
    if f == c: return vals[int(k)]
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return d0 + d1

def build_argparser():
    p = argparse.ArgumentParser()
    # Models
    p.add_argument("--selector_checkpoint", type=str, required=True,
                   help="Path to best.pt saved by training (contains cfg + head state_dict).")
    p.add_argument("--selector_model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct",
                   help="Front-end model id used during training (VLModel).")
    p.add_argument("--backbone_model_id", type=str, default="Qwen/Qwen2.5-VL",
                   help="VLM for generation (ForConditionalGeneration).")
    p.add_argument("--model_dtype", type=str, default="auto", choices=["auto","bf16","fp16","fp32"])
    # Data
    p.add_argument("--dataset_name", type=str, default="screenspot",
                   choices=["screenspot","screenspot_v2","screenspot_pro"])
    p.add_argument("--image_path", type=str, required=True,
                   help="Root folder containing images referenced by test_json.")
    p.add_argument("--test_json", type=str, required=True,
                   help="Path to dataset json/jsonl.")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--test_name", type=str, required=True)
    p.add_argument("--benchmark_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    # Generation
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--think", action="store_true")
    # Baseline file to compute regret (latency/memory)
    p.add_argument("--baseline_results_jsonl", type=str, default=None,
                   help="Precomputed baseline JSONL (no selector) to compute average regret.")
    return p

def main():
    args = build_argparser().parse_args()

    # Output paths
    out_dir = args.output_dir or os.path.join(args.backbone_model_id.replace("/", "_"), "infer")
    ensure_dir(out_dir)
    output_file = os.path.join(out_dir, f'prediction_results_selector_{args.test_name}.jsonl')
    summary_file = os.path.join(out_dir, f'benchmark_summary_selector_{args.test_name}.json')

    # Device & dtype
    if args.model_dtype == "auto":
        preferred_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    elif args.model_dtype == "bf16":
        preferred_dtype = torch.bfloat16
    elif args.model_dtype == "fp16":
        preferred_dtype = torch.float16
    else:
        preferred_dtype = torch.float32

    device_map = "auto" if torch.cuda.is_available() else None

    # ----------------- Load models & processor -----------------
    logger.info("Loading selector FE (VLModel) and head checkpoint...")
    processor_sel = AutoProcessor.from_pretrained(args.selector_model_id, trust_remote_code=True)
    relax_image_limits(processor_sel)

    # FE as bare model (no LM head)
    fe_kwargs = dict(torch_dtype=preferred_dtype, device_map=device_map, trust_remote_code=True)
    try:
        fe_kwargs["attn_implementation"] = "flash_attention_2"
    except Exception:
        pass
    try:
        fe_model = Qwen2_5_VLModel.from_pretrained(args.selector_model_id, **fe_kwargs)
    except TypeError:
        fe_kwargs.pop("attn_implementation", None)
        fe_model = Qwen2_5_VLModel.from_pretrained(args.selector_model_id, **fe_kwargs)
    fe_model.eval()
    for p in fe_model.parameters(): p.requires_grad_(False)

    # Load head from checkpoint (and buckets)
    ckpt = torch.load(args.selector_checkpoint, map_location="cpu")
    cfg = ckpt.get("cfg", {})
    buckets = cfg.get("buckets", None)
    if not buckets:
        raise RuntimeError("Checkpoint missing 'cfg.buckets'; cannot map classes to MPx.")
    buckets = [float(b) for b in buckets]  # treat as MPx values
    hidden_size = int(getattr(fe_model.config, "hidden_size", 0))
    if hidden_size <= 0:
        # Fallback: run a tiny text-only forward to infer hidden_size
        text_dummy = processor_sel.apply_chat_template(
            [{"role":"user","content":[{"type":"text","text":"hi"}]}],
            tokenize=False, add_generation_prompt=False
        )
        enc = processor_sel(text=[text_dummy], padding=True, return_tensors="pt").to(fe_model.device)
        with torch.no_grad():
            out = fe_model(**enc, output_hidden_states=True, return_dict=True)
        hidden_size = int(out.hidden_states[0].shape[-1])

    head = QwenQueryHeadClassifier(
        input_dim=hidden_size,
        num_classes=len(buckets),
        d_model=cfg.get("d_model", None),
        num_queries=cfg.get("num_queries", 64),
        num_heads=cfg.get("num_heads", 8),
        dropout=cfg.get("dropout", 0.1),
        mlp_hidden=cfg.get("mlp_hidden", 0),
        attn_layers=cfg.get("attn_layers", 1),
    )
    head.load_state_dict(ckpt["state_dict"], strict=True)
    head.to(fe_model.device, dtype=preferred_dtype)
    head.eval()
    for p in head.parameters(): p.requires_grad_(False)

    # Backbone VLM
    logger.info("Loading backbone VLM (ForConditionalGeneration)...")
    processor_vlm = AutoProcessor.from_pretrained(args.backbone_model_id, trust_remote_code=True)
    relax_image_limits(processor_vlm)

    vlm_kwargs = dict(torch_dtype=preferred_dtype, device_map=device_map, trust_remote_code=True)
    try:
        vlm_kwargs["attn_implementation"] = "flash_attention_2"
    except Exception:
        pass
    try:
        vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.backbone_model_id, **vlm_kwargs)
    except TypeError:
        vlm_kwargs.pop("attn_implementation", None)
        vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.backbone_model_id, **vlm_kwargs)
    vlm_model.eval()
    for p in vlm_model.parameters(): p.requires_grad_(False)

    # Memory baselines
    use_cuda = (next(vlm_model.parameters()).device.type == "cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    process = psutil.Process(os.getpid())

    # Parameter memory (for *estimated* optimum peaks)
    fe_param_bytes = model_param_bytes(fe_model)
    head_param_bytes = model_param_bytes(head)
    vlm_param_bytes = model_param_bytes(vlm_model)

    # ----------------- Data load -----------------
    adapter = get_dataset_adapter(args.dataset_name)
    data_all = adapter.load_dataset(args.test_json)
    if args.benchmark_size and args.benchmark_size > 0:
        rng = random.Random(args.seed)
        data = rng.sample(data_all, min(args.benchmark_size, len(data_all)))
    else:
        data = data_all
    logger.info(f"Selected samples: {len(data)} (dataset={args.dataset_name})")

    # Paths & temp
    infer_dir = ensure_dir(out_dir)
    tmp_img_dir = os.path.join(infer_dir, "_tmp_resized"); ensure_dir(tmp_img_dir)

    # Stage accumulators
    per_sample: List[SampleMetrics] = []
    errors = 0
    correct = 0
    latencies_total = []
    vlm_mems = []; head_mems = []; fe_mems = []; full_peaks = []
    regrets_latency = []
    regrets_mem = []

    # Optional: load baseline for regret (map by image_id)
    baseline_map: Dict[str, dict] = {}
    if args.baseline_results_jsonl and os.path.exists(args.baseline_results_jsonl):
        with open(args.baseline_results_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    # Key by image_id; if duplicates, keep first
                    bid = o.get("image_id", None)
                    if bid and bid not in baseline_map:
                        baseline_map[bid] = o
                except Exception:
                    pass
        logger.info(f"Loaded baseline file with {len(baseline_map)} entries.")

    # ----------------- Inference loop -----------------
    pbar = tqdm(total=len(data), desc="Selector → Resize → VLM")
    for item in data:
        try:
            # Resolve sample
            image_path = adapter.get_image_path(item, args.image_path)
            instruction = adapter.get_instruction(item)
            raw_bbox, bbox_fmt = adapter.get_ground_truth(item)
            item_id = adapter.get_item_id(item)

            if not instruction:
                logger.warning(f"Empty instruction for item {item_id}, skipping")
                pbar.update(1); continue
            if not os.path.exists(image_path):
                logger.warning(f"Image not found for item {item_id}: {image_path}, skipping")
                pbar.update(1); continue

            im = Image.open(image_path).convert("RGB")
            orig_w, orig_h = im.size
            gt_xyxy = convert_bbox_format(raw_bbox, bbox_fmt, "xyxy", orig_w, orig_h)
            x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
            if not (x2 > x1 and y2 > y1):
                logger.warning(f"Invalid bbox for {item_id}: {gt_xyxy}")
                pbar.update(1); continue
            x1 = max(0, min(int(round(x1)), orig_w - 1))
            y1 = max(0, min(int(round(y1)), orig_h - 1))
            x2 = max(0, min(int(round(x2)), orig_w - 1))
            y2 = max(0, min(int(round(y2)), orig_h - 1))
            gt_xyxy_original = [x1, y1, x2, y2]

            # ---- Stage 1: FE embed on ORIGINAL image ----
            # Prompt parity: selector should see same instruction
            if args.think:
                question = (
                    f"In this UI screenshot, I want to perform the command '{instruction}'.\n"
                    "Please provide the action to perform (enumerate in ['click', 'scroll']) and the coordinate where the cursor is moved to(integer) if click is performed.\n"
                    "Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
                    "The output answer format should be as follows:\n"
                    "<think> ... </think> <answer>[{'action': enum['click', 'scroll'], 'coordinate': [x, y]}]</answer>\n"
                    "Please strictly follow the format."
                )
            else:
                question = (
                    f"In this UI screenshot, I want to perform the command '{instruction}'.\n"
                    "Please provide the action to perform (enumerate in ['click'])"
                    "and the coordinate where the cursor is moved to(integer) if click is performed.\n"
                    "Output the final answer in <answer> </answer> tags directly."
                    "The output answer format should be as follows:\n"
                    "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
                    "Please strictly follow the format."
                )
            prompt_selector = '<image>\n' + question
            messages_sel = [{"role":"user","content":[{"type":"image","image": image_path},
                                                     {"type":"text","text": prompt_selector}]}]
            text_sel = processor_sel.apply_chat_template(messages_sel, tokenize=False, add_generation_prompt=False)
            img_inp_sel, vid_inp_sel = process_vision_info(messages_sel)
            inputs_sel = processor_sel(
                text=[text_sel], images=img_inp_sel, videos=vid_inp_sel,
                padding=True, return_tensors="pt",
            )
            # Move to FE device
            for k,v in list(inputs_sel.items()):
                if torch.is_tensor(v):
                    inputs_sel[k] = v.to(fe_model.device)

            # FE embed timing/memory
            if use_cuda: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            cpu_before = process.memory_info().rss
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = fe_model(**inputs_sel, output_hidden_states=True, return_dict=True)
                emb0 = out.hidden_states[0]         # [B,L,H]
                mask = inputs_sel["attention_mask"].to(torch.bool)  # [B,L]
            if use_cuda: torch.cuda.synchronize()
            t1 = time.perf_counter()
            cpu_after = process.memory_info().rss
            fe_peak = torch.cuda.max_memory_allocated(fe_model.device) if use_cuda else None
            fe_lat = t1 - t0
            fe_cpu_mb = bytes_to_mb(cpu_after - cpu_before)

            # ---- Stage 2: Selector head ----
            if use_cuda: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            cpu_before = process.memory_info().rss
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = head(emb0, mask)
                probs = torch.softmax(logits, dim=-1)
                pred_idx = int(probs.argmax(dim=-1)[0].item())
                pred_conf = float(probs[0, pred_idx].item())
                pred_bucket_mpx = float(buckets[pred_idx])
            if use_cuda: torch.cuda.synchronize()
            t1 = time.perf_counter()
            cpu_after = process.memory_info().rss
            head_peak = torch.cuda.max_memory_allocated(fe_model.device) if use_cuda else None
            head_lat = t1 - t0
            head_cpu_mb = bytes_to_mb(cpu_after - cpu_before)

            # ---- Stage 3: Resize to predicted MPx ----
            if use_cuda: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            cpu_before = process.memory_info().rss
            t0 = time.perf_counter()
            resized_path_or_none, (orig_w2, orig_h2), (res_w, res_h), was_resized = resize_to_mpx(
                image_path, out_dir=tmp_img_dir, target_mpx=pred_bucket_mpx, tolerance=0.1
            )
            if resized_path_or_none is None:
                resized_path = image_path
                res_w, res_h = orig_w, orig_h
            else:
                resized_path = resized_path_or_none
            if use_cuda: torch.cuda.synchronize()
            t1 = time.perf_counter()
            cpu_after = process.memory_info().rss
            resize_lat = t1 - t0
            # No GPU alloc expected, but record CPU delta
            resize_cpu_mb = bytes_to_mb(cpu_after - cpu_before)

            # ---- Stage 4: VLM generation on resized image ----
            if args.think:
                question_gen = question  # reuse
            else:
                question_gen = question
            prompt_vlm = '<image>\n' + question_gen
            messages_vlm = [{"role":"user","content":[{"type":"image","image": resized_path},
                                                     {"type":"text","text": prompt_vlm}]}]
            text_vlm = processor_vlm.apply_chat_template(messages_vlm, tokenize=False, add_generation_prompt=True)
            img_inp_vlm, vid_inp_vlm = process_vision_info(messages_vlm)
            inputs_vlm = processor_vlm(
                text=[text_vlm], images=img_inp_vlm, videos=vid_inp_vlm,
                padding=True, return_tensors="pt",
            )
            for k,v in list(inputs_vlm.items()):
                if torch.is_tensor(v):
                    inputs_vlm[k] = v.to(next(vlm_model.parameters()).device)

            # model grid → verify no global downscale beyond patch rounding
            patch_size = getattr(processor_vlm.image_processor, "patch_size", 14)
            grid_thw = inputs_vlm.get('image_grid_thw', None)
            if grid_thw is not None:
                th, tw = int(grid_thw[0][1].item()), int(grid_thw[0][2].item())
                model_h = th * patch_size
                model_w = tw * patch_size
            else:
                model_w, model_h = res_w, res_h
            # flag significant deviation
            downscale_violation = (abs(model_w - res_w) > patch_size*2) or (abs(model_h - res_h) > patch_size*2)

            # VLM timing/memory
            if use_cuda: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            cpu_before = process.memory_info().rss
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    gen_ids = vlm_model.generate(
                        **inputs_vlm,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False, temperature=1.0, top_p=None, top_k=None, use_cache=True,
                    )
                if use_cuda: torch.cuda.synchronize()
                t1 = time.perf_counter()
            except Exception as e:
                if _is_oom_error(e):
                    logger.warning(f"OOM during VLM.generate() on {item_id}: {e}")
                    _recover_after_oom(use_cuda)
                    # emit minimal record
                    record = {
                        "image_id": item_id,
                        "instruction": instruction,
                        "raw_model_input_text": text_vlm,
                        "raw_model_input_image_path": resized_path,
                        "original_image_size": [orig_w, orig_h],
                        "resized_image_size": [model_w, model_h],
                        "raw_model_output": "<oom>",
                        "pred_result": False,
                        "oom": True,
                        "error_stage": "vlm_generate",
                        "dataset_name": args.dataset_name,
                    }
                    with open(output_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                    errors += 1
                    pbar.update(1)
                    continue
                raise
            cpu_after = process.memory_info().rss
            vlm_peak = torch.cuda.max_memory_allocated(next(vlm_model.parameters()).device) if use_cuda else None
            vlm_lat = t1 - t0
            vlm_cpu_mb = bytes_to_mb(cpu_after - cpu_before)

            # Decode & score
            in_ids = inputs_vlm["input_ids"]
            gen_trimmed = [out_ids[len(in_ids[i]):] for i, out_ids in enumerate(gen_ids)]
            gen_tokens = int(gen_trimmed[0].shape[-1]) if gen_trimmed else int(gen_ids.shape[-1])
            text_input_tokens = int(in_ids.shape[-1])
            text_input_chars = len(text_vlm)
            response_list = processor_vlm.batch_decode(gen_trimmed, skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False)
            response = response_list[0] if response_list else ""
            ext = extract_coord(response)
            if not ext["found"]:
                success = False
                pred_mx, pred_my = 0, 0
            else:
                pred_x, pred_y = ext["values"]
                pred_mx, pred_my = clamp_to_image(pred_x, pred_y, model_w, model_h)
                # Map GT orig -> model space
                sx = model_w / float(orig_w); sy = model_h / float(orig_h)
                mx1 = max(0, min(int(round(x1*sx)), model_w-1))
                my1 = max(0, min(int(round(y1*sy)), model_h-1))
                mx2 = max(0, min(int(round(x2*sx)), model_w-1))
                my2 = max(0, min(int(round(y2*sy)), model_h-1))
                gt_xyxy_model = [mx1, my1, mx2, my2]
                success = point_in_bbox_xyxy(pred_mx, pred_my, gt_xyxy_model)

            if success: correct += 1
            total_lat = fe_lat + head_lat + resize_lat + vlm_lat

            # ----- Memory reporting -----
            # Full-peak with both models resident = max of CUDA peak seen so far this sample.
            # We’ll conservatively take the max of FE/HEAD/VLM peaks:
            stage_peaks = [x for x in [fe_peak, head_peak, vlm_peak] if x is not None]
            total_full_peak_mb = bytes_to_mb(max(stage_peaks)) if stage_peaks else None

            # Estimated "optimum" head-only peak = (fe+head params) + (FE/Head activation delta)
            # Approx activation deltas as "stage peak - idle params", but both models are resident,
            # so we use stage peaks as activation/workspace cost and add the *relevant* params explicitly.
            est_head_opt_mb = bytes_to_mb(fe_param_bytes + head_param_bytes + (head_peak or 0))
            est_vlm_opt_mb  = bytes_to_mb(vlm_param_bytes + (vlm_peak or 0))

            # latency/mem regret vs baseline (if available) — match by image_id
            if item_id in baseline_map:
                b = baseline_map[item_id]
                base_lat = float(b.get("latency_s", 0.0))
                base_mem = float(b.get("gpu_mem_MB", 0.0)) if b.get("gpu_mem_MB") is not None else 0.0
                regrets_latency.append(total_lat - base_lat)
                # Compare baseline mem to the *estimated optimum* peak (pipeline memory if head+vlm done separately)
                opt_peak_mb = max(est_head_opt_mb or 0.0, est_vlm_opt_mb or 0.0)
                regrets_mem.append(opt_peak_mb - base_mem)

            # Dist to GT center (in model space if we computed gt_xyxy_model)
            if ext["found"]:
                gt_cx = (mx1+mx2)/2.0; gt_cy = (my1+my2)/2.0
                dist_px = ((pred_mx - gt_cx)**2 + (pred_my - gt_cy)**2) ** 0.5
            else:
                gt_cx = gt_cy = 0.0; dist_px = 0.0

            # Record per-sample JSONL
            record = {
                "image_id": item_id,
                "instruction": instruction,
                "raw_model_input_text": text_vlm,
                "raw_model_input_image_path": resized_path,
                "original_image_size": [orig_w, orig_h],
                "resized_image_size": [model_w, model_h],
                "raw_model_output": response,
                "pred_result": success,
                "pred_point_model_pixels": [pred_mx, pred_my],
                "gt_bbox_xyxy_original": gt_xyxy_original,
                "text_input_tokens": text_input_tokens,
                "text_input_chars": text_input_chars,
                "generated_tokens": gen_tokens,
                # timings
                "fe_embed_latency_s": fe_lat,
                "head_latency_s": head_lat,
                "resize_latency_s": resize_lat,
                "vlm_latency_s": vlm_lat,
                "total_latency_s": total_lat,
                # GPU mem peaks per stage (as seen with both models resident)
                "fe_embed_gpu_mem_MB": bytes_to_mb(fe_peak) if fe_peak is not None else None,
                "head_gpu_mem_MB": bytes_to_mb(head_peak) if head_peak is not None else None,
                "vlm_gpu_mem_MB": bytes_to_mb(vlm_peak) if vlm_peak is not None else None,
                "total_full_peak_MB": total_full_peak_mb,
                # CPU deltas
                "fe_embed_cpu_mem_MB": fe_cpu_mb,
                "head_cpu_mem_MB": head_cpu_mb,
                "vlm_cpu_mem_MB": vlm_cpu_mb,
                # estimated optimum peaks
                "est_opt_peak_head_MB": est_head_opt_mb,
                "est_opt_peak_vlm_MB": est_vlm_opt_mb,
                # selector info
                "selector_pred_bucket_mpx": pred_bucket_mpx,
                "selector_confidence": pred_conf,
                "downscale_violation": downscale_violation,
                "dataset_name": args.dataset_name,
                "selector_model_id": args.selector_model_id,
                "backbone_model_id": args.backbone_model_id,
            }
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

            per_sample.append(SampleMetrics(
                image_id=item_id, instruction=instruction,
                success=success, dist_to_gt_center_pixels=dist_px,
                selector_pred_bucket_mpx=pred_bucket_mpx, selector_confidence=pred_conf,
                original_image_size=(orig_w, orig_h), resized_image_size=(model_w, model_h),
                text_input_tokens=text_input_tokens, text_input_chars=text_input_chars,
                generated_tokens=gen_tokens,
                fe_embed_latency_s=fe_lat, fe_embed_gpu_mem_MB=bytes_to_mb(fe_peak) if fe_peak else None,
                fe_embed_cpu_mem_MB=fe_cpu_mb,
                head_latency_s=head_lat, head_gpu_mem_MB=bytes_to_mb(head_peak) if head_peak else None,
                head_cpu_mem_MB=head_cpu_mb,
                resize_latency_s=resize_lat,
                vlm_latency_s=vlm_lat, vlm_gpu_mem_MB=bytes_to_mb(vlm_peak) if vlm_peak else None,
                vlm_cpu_mem_MB=vlm_cpu_mb,
                total_latency_s=total_lat,
                total_full_peak_MB=total_full_peak_mb,
                est_opt_peak_head_MB=est_head_opt_mb, est_opt_peak_vlm_MB=est_vlm_opt_mb,
                downscale_violation=downscale_violation,
                dataset_name=args.dataset_name,
                raw_model_output=response, raw_model_input_text=text_vlm,
                raw_model_input_image_path=resized_path,
            ))

            # stage arrays
            latencies_total.append(total_lat)
            if total_full_peak_mb is not None: full_peaks.append(total_full_peak_mb)
            if vlm_peak is not None: vlm_mems.append(bytes_to_mb(vlm_peak))
            if head_peak is not None: head_mems.append(bytes_to_mb(head_peak))
            if fe_peak is not None: fe_mems.append(bytes_to_mb(fe_peak))

        except Exception as e:
            if _is_oom_error(e):
                logger.warning(f"OOM on sample: {e}")
                _recover_after_oom(use_cuda)
            else:
                logger.exception(f"Error on sample: {e}")
            errors += 1
        finally:
            pbar.update(1)
    pbar.close()

    # ----------------- Summary -----------------
    total = len(per_sample)
    acc = (sum(1 for s in per_sample if s.success) / total) if total > 0 else 0.0
    lat_avg = sum(latencies_total)/len(latencies_total) if latencies_total else 0.0
    lat_p50 = percentile(latencies_total, 50)
    lat_p95 = percentile(latencies_total, 95)
    full_peak_avg = sum(full_peaks)/len(full_peaks) if full_peaks else None

    # Regret wrt baseline
    avg_regret_latency = sum(regrets_latency)/len(regrets_latency) if regrets_latency else None
    avg_regret_mem = sum(regrets_mem)/len(regrets_mem) if regrets_mem else None

    # Per-resolution accuracy (by selected bucket)
    res_stats: Dict[str, Dict[str, float]] = {}
    by_bucket: Dict[float, List[SampleMetrics]] = {}
    for s in per_sample:
        by_bucket.setdefault(s.selector_pred_bucket_mpx, []).append(s)
    for b, arr in by_bucket.items():
        k = f"{b}mpx"
        res_stats[k] = {
            "samples": len(arr),
            "correct": sum(1 for x in arr if x.success),
            "accuracy": sum(1 for x in arr if x.success)/len(arr),
            "avg_vlm_latency": sum(x.vlm_latency_s for x in arr)/len(arr),
        }

    summary = {
        "total_samples": total,
        "correct": sum(1 for s in per_sample if s.success),
        "errors": errors,
        "accuracy": acc,
        "latency_avg_s": lat_avg,
        "latency_p50_s": lat_p50,
        "latency_p95_s": lat_p95,
        "avg_total_full_peak_MB": full_peak_avg,
        "resolution_stats_by_selected_bucket": res_stats,
        "notes": {
            "selector_model_id": args.selector_model_id,
            "backbone_model_id": args.backbone_model_id,
            "selector_checkpoint": args.selector_checkpoint,
            "dataset_name": args.dataset_name,
            "test_name": args.test_name,
        },
        "baseline_comparison": {
            "baseline_file": args.baseline_results_jsonl,
            "avg_regret_latency_s": avg_regret_latency,
            "avg_regret_memory_MB": avg_regret_mem,
            "explanation": "Regrets are (selector total latency - baseline latency) and (estimated optimum selector peak - baseline gpu_mem_MB) averaged over matched image_id rows."
        }
    }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved per-sample to {output_file}")
    logger.info(f"Saved summary to {summary_file}")


if __name__ == "__main__":
    main()
