"""
Dynamic ViT-based resize selector (DINOv3 / OpenCLIP) for the GUI-VLM benchmark.

This is a drop-in alternative to the feature-based selector in benchmark_selector.py.
It loads a *frozen* ViT backbone to compute a global [CLS] embedding for an image,
then applies a trained MLP head (saved as best.pt by train.py) to choose an MPX bucket.
The chosen resize is applied once before sending the image to the VLM (Qwen2.5-VL).

Per-item we log the same latency keys as before so summaries remain comparable:
  - selector_feature_latency_s  (now: ViT preprocess + forward time)
  - selector_inference_latency_s (MLP head forward time)
  - model_latency_s
  - end_to_end_latency_s

Notes
-----
* DINO supports --resize-mode normal|no_resize. In no_resize we smart-resize to the
  nearest multiple-of-16 without center crop or fixed target size.
* OpenCLIP always resizes using its preprocess. If --resize-mode no_resize is passed
  for OpenCLIP, it will be ignored with a warning.
* The MLP head architecture is reconstructed dynamically from the Linear weight
  shapes in best.pt (no need to pass hidden sizes).

Usage
-----
python dynamic_resizer_vit.py \
  --model_path Qwen/Qwen2.5-VL \
  --image_path /path/to/images_root \
  --test_json /path/to/test.jsonl \
  --test_name screenspot_dev \
  --dataset_name screenspot \
  --best_pt /path/to/runs/fold_0/best.pt \
  --backbone dinov3 --dinov3_id facebook/dinov3-vits16-pretrain-lvd1689m \
  --resize-mode normal \
  --mpx_buckets 1,2,4,6,8

# DINO without fixed resize (variable HxW kept to multiples of 16):
#   --backbone dinov3 --resize-mode no_resize
# OpenCLIP (always resizes internally):
#   --backbone openclip --openclip-arch ViT-B-16 --openclip-pretrained openai
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from tqdm import tqdm

def _sanitize_cuda_env_for_single_gpu():
    # If only one device is supposed to be visible, force LOCAL_RANK to 0.
    # Also default CUDA_VISIBLE_DEVICES to "0" if unset (harmless if already set).
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    lr = os.environ.get("LOCAL_RANK", None)
    # Many launchers set LOCAL_RANK for DDP; clamp to 0 for single-GPU usage.
    if lr is not None:
        try:
            if int(lr) != 0:
                os.environ["LOCAL_RANK"] = "0"
        except Exception:
            os.environ["LOCAL_RANK"] = "0"
_sanitize_cuda_env_for_single_gpu()

import numpy as np

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

# Backbones
from transformers import AutoImageProcessor, AutoModel  # DINOv3
import open_clip  # OpenCLIP

# Reuse core helpers & VLM runner from your existing benchmark code
from benchmark_selector import (
    ensure_dir,
    resize_to_mpx,
    load_model_and_processors,
    run_vlm_once,
    convert_bbox_format,
    get_dataset_adapter,
)

# ----------------------------- Logging ---------------------------------------
logging.basicConfig()
logger = logging.getLogger("dynamic_resizer_vit")
logger.setLevel(logging.INFO)

# ----------------------------- Dataset row -----------------------------------
@dataclass
class SampleRow:
    image_id: str
    instruction: str
    image_path: str
    orig_w: int
    orig_h: int
    gt_xyxy_original: List[float]

# ----------------------------- Backbones -------------------------------------
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)


def _snap_to_multiple(x: int, multiple: int) -> int:
    up = max(multiple, round(x / multiple) * multiple)
    down = max(multiple, (x // multiple) * multiple)
    if abs(up - x) < abs(x - down):
        return up
    if abs(up - x) > abs(x - down):
        return down
    return up


def smart_resize_keep_ratio_to_multiple(img: Image.Image, multiple: int = 16, search_radius: int = 6) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w0, h0 = img.size
    aspect0 = w0 / h0
    base_k = max(1, round(h0 / multiple))
    candidates = []
    for dk in range(-search_radius, search_radius + 1):
        k = max(1, base_k + dk)
        nh = k * multiple
        nw = _snap_to_multiple(int(round(nh * aspect0)), multiple)
        if nw < multiple or nh < multiple:
            continue
        aspect_err = abs((nw / nh) - aspect0)
        scale_drift = abs(nh / h0 - 1.0)
        candidates.append((aspect_err, scale_drift, nh, nw))
    if not candidates:
        nh = _snap_to_multiple(h0, multiple)
        nw = _snap_to_multiple(w0, multiple)
    else:
        candidates.sort(key=lambda t: (t[0], t[1]))
        _, _, nh, nw = candidates[0]
    return img if (nh == h0 and nw == w0) else img.resize((nw, nh), resample=Image.BICUBIC)


class Dinov3CLSExtractor(nn.Module):
    def __init__(self, model_id: str, device: torch.device, freeze: bool = True):
        super().__init__()
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)

        h = self.processor.size["height"]; w = self.processor.size["width"]
        self.target_size = {"height": h, "width": w}
        with torch.no_grad():
            out = self.model(pixel_values=torch.zeros(1,3,h,w,device=self.device), return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        self.mean = torch.tensor(self.processor.image_mean, dtype=torch.float32).view(3,1,1)
        self.std  = torch.tensor(self.processor.image_std,  dtype=torch.float32).view(3,1,1)
        self.to_tensor = transforms.ToTensor()

    def preprocess(self, img: Image.Image, resize_mode: str) -> Dict[str, torch.Tensor]:
        if getattr(img, "mode", None) != "RGB":
            img = img.convert("RGB")
        if resize_mode == "normal":
            batch = self.processor(images=[img], return_tensors="pt", do_resize=True,
                                   size=self.target_size, do_center_crop=False,
                                   do_rescale=True, do_normalize=True)
            return {"pixel_values": batch["pixel_values"]}
        # no_resize path: per-image smart-resize -> per-image normalize (no stacking)
        img = smart_resize_keep_ratio_to_multiple(img, multiple=16)
        ten = self.to_tensor(img)
        ten = (ten - self.mean) / self.std
        return {"pixel_values_list": [ten]}

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.device != self.device:
            pixel_values = pixel_values.to(self.device, non_blocking=True)
        out = self.model(pixel_values=pixel_values, return_dict=True)
        return out.last_hidden_state[:, 0, :]


class OpenCLIPCLSExtractor(nn.Module):
    def __init__(self, arch: str, pretrained: str, device: torch.device, freeze: bool = True):
        super().__init__()
        self.device = device
        self.model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)
        # Peek embedding dim by enabling token outputs
        with torch.no_grad():
            visual = self.model.visual
            saved = (getattr(visual, "output_tokens", False), visual.attn_pool, visual.proj)
            visual.output_tokens = True; visual.attn_pool = None; visual.proj = None
            cls, _ = visual(torch.zeros(1,3,224,224,device=self.device))
            visual.output_tokens, visual.attn_pool, visual.proj = saved
        self.embed_dim = int(cls.shape[-1])

    def preprocess(self, img: Image.Image, resize_mode: str) -> Dict[str, torch.Tensor]:
        if getattr(img, "mode", None) != "RGB":
            img = img.convert("RGB")
        if resize_mode == "no_resize":
            logger.warning("OpenCLIP ignores --resize-mode no_resize; using its default preprocess instead.")
        return {"pixel_values": torch.stack([self.clip_preprocess(img)], 0)}

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        visual = self.model.visual
        saved = (getattr(visual, "output_tokens", False), visual.attn_pool, visual.proj)
        visual.output_tokens = True; visual.attn_pool = None; visual.proj = None
        cls, _ = visual(pixel_values)
        visual.output_tokens, visual.attn_pool, visual.proj = saved
        return cls


# ----------------------------- MLP head loader --------------------------------
class DynamicMLPHead(nn.Module):
    """Rebuild an MLP head as used in train.py from a saved state_dict.

    Layout: [Linear, GELU, Dropout]*N + Linear
    Hidden sizes are inferred from linear weight shapes.
    """
    def __init__(self, state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        # Extract linear weight keys in numerical order: net.<idx>.weight
        wkeys = [k for k in state_dict.keys() if k.endswith('.weight') and '.net.' in k or k.startswith('net.')]
        def _idx(k: str) -> int:
            try:
                parts = k.split('.')
                # find the integer right after 'net'
                i = parts.index('net') + 1 if 'net' in parts else 1
                return int(parts[i])
            except Exception:
                return 1 << 30
        wkeys.sort(key=_idx)
        shapes = [state_dict[k].shape for k in wkeys]
        if not shapes:
            raise RuntimeError("best.pt missing linear weights for the MLP head")
        in_dim = int(shapes[0][1])
        hidden_dims = [int(s[0]) for s in shapes[:-1]]
        out_dim = int(shapes[-1][0])

        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(p=0.1)]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)

        # Try loading with common wrapping conventions
        loaded = False
        for key in ("state_dict", "model", "net", None):
            blob = state_dict if key is None else {k.split('net.',1)[-1] if k.startswith('net.') else k: v for k,v in state_dict.items()}
            try:
                self.load_state_dict(state_dict if key is None else state_dict[key], strict=False)
                loaded = True
                break
            except Exception:
                continue
        if not loaded:
            # Fallback: filter to only keys that match our Sequential
            own = self.state_dict()
            filt = {k: v for k, v in state_dict.items() if k in own and v.shape == own[k].shape}
            self.load_state_dict(filt, strict=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_head(best_pt_path: str, device: torch.device) -> DynamicMLPHead:
    blob = torch.load(best_pt_path, map_location="cpu")
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    head = DynamicMLPHead(sd).to(device)
    head.eval()
    return head


# ----------------------------- Argparse --------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Dataset + VLM model
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL")
    p.add_argument("--image_path", type=str, required=True)
    p.add_argument("--test_json", type=str, required=True)
    p.add_argument("--test_name", type=str, required=True)
    p.add_argument("--dataset_name", type=str, default="screenspot",
                   choices=["screenspot", "screenspot_v2", "screenspot_pro"])
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--benchmark_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)

    # Buckets / selector
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated MPX buckets. MUST match training buckets.")
    p.add_argument("--best_pt", type=str, required=True, help="Path to best.pt saved by train.py")

    # Baseline reuse (optional)
    p.add_argument("--unmodified_run_dir", type=str, default=None,
                   help="Path to a prior baseline (no-resize) run directory.")

    # Backbone + preprocessing
    p.add_argument("--backbone", type=str, default="dinov3", choices=["dinov3", "openclip"])
    p.add_argument("--resize-mode", type=str, default="normal", choices=["normal", "no_resize"])
    p.add_argument("--dinov3_id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--openclip-arch", type=str, default="ViT-B-16")
    p.add_argument("--openclip-pretrained", type=str, default="openai")

    return p


# ----------------------------- Helpers ---------------------------------------

def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    k = (len(vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return vals[int(k)]
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return d0 + d1


def _load_baseline_no_resize(unmodified_dir: str, test_name: str) -> Dict[str, Dict[str, Any]]:
    from benchmark_selector import load_baseline_no_resize as _impl
    return _impl(unmodified_dir, test_name)


def _build_rows(adapter, dataset_name: str, image_root: str, test_json: str) -> List[SampleRow]:
    raw = adapter.load_dataset(test_json)
    rows: List[SampleRow] = []
    for item in tqdm(raw, desc="Loading dataset rows", total=len(raw)):
        try:
            img_path = adapter.get_image_path(item, image_root)
            instr = adapter.get_instruction(item)
            gt, fmt = adapter.get_ground_truth(item)
            iid = adapter.get_item_id(item)
            if not instr:
                continue
            with Image.open(img_path) as im:
                w, h = im.size
            gt_xyxy = convert_bbox_format(gt, fmt, "xyxy", w, h)
            if not (gt_xyxy[2] > gt_xyxy[0] and gt_xyxy[3] > gt_xyxy[1]):
                continue
            rows.append(SampleRow(iid, instr, img_path, w, h, [float(v) for v in gt_xyxy]))
        except Exception as e:
            logger.warning(f"Skipping sample due to error: {e}")
    return rows


def _open_extractor(args, device: torch.device):
    if args.backbone == "dinov3":
        return Dinov3CLSExtractor(args.dinov3_id, device=device, freeze=True)
    else:
        return OpenCLIPCLSExtractor(args.openclip_arch, args.openclip_pretrained, device=device, freeze=True)


def _vit_feature(extractor, img: Image.Image, resize_mode: str, device: torch.device) -> Tuple[torch.Tensor, float]:
    t0 = time.perf_counter()
    pre = extractor.preprocess(img, resize_mode)
    if "pixel_values" in pre:
        pv = pre["pixel_values"].to(device, non_blocking=True)
        with torch.no_grad():
            feat = extractor(pv)
    else:
        # single variable-size tensor
        pv = pre["pixel_values_list"][0].unsqueeze(0).to(device, non_blocking=True)
        with torch.no_grad():
            feat = extractor(pv)
    secs = time.perf_counter() - t0
    return feat[0].detach(), secs


# ----------------------------- Main ------------------------------------------

def main():
    args = build_argparser().parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Please run on a machine with an available CUDA device.")

    bucket_list = [float(x) for x in args.mpx_buckets.split(",") if x.strip()]
    num_scales = len(bucket_list)

    # Output dirs
    out_dir = ensure_dir(args.output_dir) if args.output_dir else ensure_dir(os.path.join(args.model_path, "infer"))
    run_dir = ensure_dir(os.path.join(out_dir, f"selector_run_{args.test_name}"))
    per_item_path = os.path.join(run_dir, f"selector_results_{args.test_name}.jsonl")
    summary_path  = os.path.join(run_dir, f"selector_summary_{args.test_name}.json")

    # Optional baseline reuse
    baseline_by_id: Dict[str, Dict[str, Any]] = {}
    if args.unmodified_run_dir:
        try:
            baseline_by_id = _load_baseline_no_resize(args.unmodified_run_dir, args.test_name)
            logger.info(f"Loaded baseline from {args.unmodified_run_dir} ({len(baseline_by_id)} items)")
        except Exception:
            logger.warning("No usable baseline found in --unmodified_run_dir; will compute on the fly.")

    # Dataset
    adapter = get_dataset_adapter(args.dataset_name)
    rows = _build_rows(adapter, args.dataset_name, args.image_path, args.test_json)
    if not rows:
        logger.warning("No valid samples to process.")
        return

    # VLM
    vlm_model, vlm_processor = load_model_and_processors(args.model_path)
    device = next(vlm_model.parameters()).device

    # ViT + MLP head
    extractor = _open_extractor(args, device)
    head = load_head(args.best_pt, device)
    # Sanity: head out-dim vs buckets
    last_linear = [m for m in head.modules() if isinstance(m, nn.Linear)][-1]
    if last_linear.out_features != num_scales:
        logger.warning(
            f"Head output dim ({last_linear.out_features}) != len(mpx_buckets) ({num_scales}). "
            "Make sure --mpx_buckets matches training.")

    # Loop
    tmp_img_dir = ensure_dir(os.path.join(run_dir, "_tmp_resized"))

    per_item_lat_feat: List[float] = []
    per_item_lat_sel:  List[float] = []
    per_item_lat_model:List[float] = []
    per_item_lat_e2e:  List[float] = []
    model_lat_deltas:  List[float] = []
    e2e_lat_deltas:    List[float] = []
    acc_pairs:         List[Tuple[bool,bool]] = []
    successes = 0

    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in tqdm(rows, desc=f"Selecting + running VLM ({args.test_name})", total=len(rows)):
            # Baseline
            base_rec = baseline_by_id.get(r.image_id)
            if base_rec is None:
                # compute on the fly at ORIGINAL res
                base_rec = run_vlm_once(
                    model=vlm_model, processor=vlm_processor, device=device,
                    image_path=r.image_path,
                    instruction=r.instruction,
                    max_new_tokens=args.max_new_tokens,
                    orig_w=r.orig_w, orig_h=r.orig_h,
                    gt_xyxy_original=r.gt_xyxy_original,
                    dataset_name=args.dataset_name,
                )
                baseline_by_id[r.image_id] = base_rec

            # ViT features
            with Image.open(r.image_path) as im:
                feat, feat_secs = _vit_feature(extractor, im, args.resize_mode, device)
            per_item_lat_feat.append(feat_secs)

            # Head -> bucket
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = head(feat.unsqueeze(0).to(device))
                probs = torch.softmax(logits.float(), dim=-1)[0].tolist()
                idx = int(torch.argmax(logits, dim=-1)[0].item())
            sel_secs = time.perf_counter() - t0
            per_item_lat_sel.append(sel_secs)
            chosen_bucket = float(bucket_list[idx if idx < len(bucket_list) else -1])

            # Resize and run VLM
            resized_path, (ow, oh), (nw, nh), was_resized = resize_to_mpx(
                r.image_path, out_dir=tmp_img_dir, target_mpx=chosen_bucket, tolerance=0.1
            )
            if resized_path is None:
                resized_path = r.image_path

            vlm_rec = run_vlm_once(
                model=vlm_model, processor=vlm_processor, device=device,
                image_path=resized_path,
                instruction=r.instruction,
                max_new_tokens=args.max_new_tokens,
                orig_w=r.orig_w, orig_h=r.orig_h,
                gt_xyxy_original=r.gt_xyxy_original,
                dataset_name=args.dataset_name,
            )
            model_secs = float(vlm_rec.get("latency_s", 0.0))
            success = bool(vlm_rec.get("success", False))
            successes += int(success)

            e2e_secs = feat_secs + sel_secs + model_secs
            per_item_lat_model.append(model_secs)
            per_item_lat_e2e.append(e2e_secs)

            # Pair with baseline
            base_ok = (base_rec is not None) and (not base_rec.get("oom", False))
            base_model_s = float(base_rec.get("latency_s", 0.0)) if base_ok else None
            base_success = bool(base_rec.get("pred_result", base_rec.get("success", False))) if base_ok else None
            if base_ok:
                model_lat_deltas.append(model_secs - base_model_s)
                e2e_lat_deltas.append(e2e_secs - base_model_s)
                acc_pairs.append((base_success, success))

            rec = {
                "image_id": r.image_id,
                "instruction": r.instruction,
                "raw_model_input_image_path": resized_path,
                "original_image_size": [r.orig_w, r.orig_h],
                "selector_feature_latency_s": feat_secs,
                "selector_inference_latency_s": sel_secs,
                "model_latency_s": model_secs,
                "end_to_end_latency_s": e2e_secs,
                "selected_bucket_mpx": chosen_bucket,
                "selected_index": idx,
                "selector_probs": probs,
                "was_resized": bool(was_resized),
                "success": success,
                "dataset_name": args.dataset_name,
                "pred_point_model_pixels": vlm_rec.get("pred_point_model_pixels"),
                "gt_bbox_xyxy_model": vlm_rec.get("gt_bbox_xyxy_model"),
                "dist_to_gt_center_pixels": vlm_rec.get("dist_to_gt_center_pixels"),
                "raw_model_output": vlm_rec.get("raw_model_output", ""),
                "selector_feature_type": f"{args.backbone}_cls",
                "resize_mode": args.resize_mode,
            }
            if base_ok:
                rec["baseline"] = {
                    "model_latency_s": base_model_s,
                    "success": base_success,
                    "was_resized": False,
                }
            out_f.write(json.dumps(rec) + "\n")

    # Summary
    n_items = len(rows)
    acc = successes / max(1, n_items)
    summary = {
        "n_items": n_items,
        "acc": acc,
        "selector_feature_latency_s_p50": percentile(per_item_lat_feat, 50),
        "selector_feature_latency_s_p90": percentile(per_item_lat_feat, 90),
        "selector_inference_latency_s_p50": percentile(per_item_lat_sel, 50),
        "selector_inference_latency_s_p90": percentile(per_item_lat_sel, 90),
        "model_latency_s_p50": percentile(per_item_lat_model, 50),
        "model_latency_s_p90": percentile(per_item_lat_model, 90),
        "end_to_end_latency_s_p50": percentile(per_item_lat_e2e, 50),
        "end_to_end_latency_s_p90": percentile(per_item_lat_e2e, 90),
    }
    if model_lat_deltas:
        summary.update({
            "model_latency_delta_vs_baseline_s_p50": percentile(model_lat_deltas, 50),
            "model_latency_delta_vs_baseline_s_p90": percentile(model_lat_deltas, 90),
            "end_to_end_latency_delta_vs_baseline_s_p50": percentile(e2e_lat_deltas, 50),
            "end_to_end_latency_delta_vs_baseline_s_p90": percentile(e2e_lat_deltas, 90),
        })
    if acc_pairs:
        base_acc = sum(1 for b,_ in acc_pairs if b) / len(acc_pairs)
        summary["baseline_acc"] = base_acc
        summary["acc_delta_vs_baseline"] = acc - base_acc

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Wrote per-item results to: {per_item_path}")
    logger.info(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
