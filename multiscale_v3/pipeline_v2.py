from __future__ import annotations
"""
Cross‑Attention selector pipeline (inference) for dynamic resize → VLM.

This pipeline loads the *new* selector trained by train.py (CrossAttnSelector)
that consumes DINOv3 *patch tokens* and predicts a resize bucket (in MPX).
After the bucket is chosen, we resize the raw image accordingly and send it to
the VLM (e.g., Qwen2.5‑VL) exactly like the baseline pipeline.

Differences vs. your previous pipeline
--------------------------------------
* Selector is **cross‑attention over patch tokens** (not a CLS+MLP head).
* We reconstruct the selector architecture **from the saved best.pt** so you
  don’t have to pass hidden sizes or depth; only `num_heads` may need an
  override (defaults to 6, which matches the training default).
* DINO preprocessing keeps original aspect and snaps H×W to a multiple of the
  patch size (smart‑resize), matching train-time tokenization.

Outputs per item (JSONL) remain comparable:
  - selector_feature_latency_s  (DINO preprocess + forward time)
  - selector_inference_latency_s (selector forward time)
  - model_latency_s
  - end_to_end_latency_s

Usage
-----
python pipeline.py \
  --model_path Qwen/Qwen2.5-VL \
  --image_path /path/to/images_root \
  --test_json /path/to/test.jsonl \
  --test_name screenspot_dev \
  --dataset_name screenspot \
  --best_pt /path/to/runs_cross_attn/fold_00_best.pt \
  --mpx_buckets 1,2,4,6,8 \
  --dinov3_id facebook/dinov3-vits16-pretrain-lvd1689m

Optional knobs:
  --selector-num-heads 6      # only needed if you trained with a non-default
  --cache-dir /tmp/dino_cache  # enable token caching across runs
"""

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

# -----------------------------------------------------------------------------
# Utilities shared with your benchmark codebase
# -----------------------------------------------------------------------------
from benchmark_selector import (
    ensure_dir,
    resize_to_mpx,
    load_model_and_processors,
    run_vlm_once,
    convert_bbox_format,
    get_dataset_adapter,
)

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig()
logger = logging.getLogger("pipeline_cross_attn")
logger.setLevel(logging.INFO)

# -----------------------------------------------------------------------------
# Determinism / single‑GPU safety
# -----------------------------------------------------------------------------
def _sanitize_cuda_env_for_single_gpu():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    lr = os.environ.get("LOCAL_RANK")
    if lr is not None:
        try:
            if int(lr) != 0:
                os.environ["LOCAL_RANK"] = "0"
        except Exception:
            os.environ["LOCAL_RANK"] = "0"
_sanitize_cuda_env_for_single_gpu()

# -----------------------------------------------------------------------------
# Dataset row representation
# -----------------------------------------------------------------------------
@dataclass
class SampleRow:
    image_id: str
    instruction: str
    image_path: str
    orig_w: int
    orig_h: int
    gt_xyxy_original: List[float]

# -----------------------------------------------------------------------------
# DINOv3 PATCH‑TOKEN EXTRACTOR (keeps aspect; sizes to multiples of patch size)
# -----------------------------------------------------------------------------
class Dinov3PatchExtractor(nn.Module):
    """
    Produces DINO tokens (including CLS at index 0) for a single image.
    Smart‑resizes H,W to multiples of the ViT patch size while staying close to
    the original scale/aspect (mirrors training).
    """
    def __init__(self, model_id: str, device: torch.device, freeze: bool = True):
        super().__init__()
        self.device = device
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(not freeze)

        # discover embed dim and (if available) patch size
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=device)
            out = self.model(pixel_values=dummy, return_dict=True)
        self.embed_dim = int(out.last_hidden_state.shape[-1])

        self.mean = torch.tensor(self.proc.image_mean, dtype=torch.float32).view(3, 1, 1)
        self.std  = torch.tensor(self.proc.image_std,  dtype=torch.float32).view(3, 1, 1)
        self.to_tensor = T.ToTensor()
        self.patch_size = int(getattr(getattr(self.model, "config", object()), "patch_size", 16))

    # -------- smart‑resize to multiples of patch size (keeps aspect/scale) -----
    @staticmethod
    def _smart_size(H: int, W: int, ps: int, r: int = 4) -> Tuple[int, int]:
        mH0, mW0 = max(1, round(H / ps)), max(1, round(W / ps))
        best = None
        for mH in range(max(1, mH0 - r), mH0 + r + 1):
            for mW in range(max(1, mW0 - r), mW0 + r + 1):
                Ht, Wt = mH * ps, mW * ps
                sH, sW = Ht / max(1e-6, H), Wt / max(1e-6, W)
                J = 2.0 * abs(sH - sW) + abs(sH - 1.0) + abs(sW - 1.0)
                cand = (J, Ht, Wt)
                if best is None or cand < best:
                    best = cand
        return int(best[1]), int(best[2])  # type: ignore

    def forward_tokens_one(self, im: Image.Image) -> Dict[str, Any]:
        if im.mode != "RGB":
            im = im.convert("RGB")
        t = self.to_tensor(im)
        t = (t - self.mean) / self.std
        H, W = t.shape[1], t.shape[2]
        Ht, Wt = self._smart_size(H, W, self.patch_size)
        t = T.functional.resize(t, [Ht, Wt], antialias=True).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=t, return_dict=True)
        toks = out.last_hidden_state[0]  # [1+N, D] (CLS first)
        nH, nW = Ht // self.patch_size, Wt // self.patch_size
        return {"tokens": toks, "grid_hw": (nH, nW), "image_hw": (Ht, Wt), "patch_size": self.patch_size}

# -----------------------------------------------------------------------------
# CROSS‑ATTN SELECTOR (matches the train‑time module)
# -----------------------------------------------------------------------------
class MultiheadCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, attn_dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(attn_dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, Q, D = q.shape
        N = kv.shape[1]
        H = self.num_heads
        dh = self.d_head

        qh = self.q_proj(q).view(B, Q, H, dh).transpose(1, 2)      # [B,H,Q,dh]
        kh = self.k_proj(kv).view(B, N, H, dh).transpose(1, 2)     # [B,H,N,dh]
        vh = self.v_proj(kv).view(B, N, H, dh).transpose(1, 2)     # [B,H,N,dh]

        attn = torch.matmul(qh, kh.transpose(-2, -1)) / (dh ** 0.5)  # [B,H,Q,N]
        if key_padding_mask is not None:
            mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)      # [B,1,1,N]  True=valid → keep
            attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, vh)                                 # [B,H,Q,dh]
        out = out.transpose(1, 2).contiguous().view(B, Q, D)
        return self.out_proj(out)

class CrossAttnDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0, attn_dropout: float = 0.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MultiheadCrossAttention(d_model, num_heads, attn_dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        q = q + self.drop1(self.cross_attn(self.norm1(q), kv, key_padding_mask))
        q = q + self.drop2(self.mlp(self.norm2(q)))
        return q

class CrossAttnMultiQueryClassifier(nn.Module):
    """
    Q learnable queries attend over patch tokens; per-query class scores are
    pooled via logsumexp to produce final logits for K classes.
    """
    def __init__(self, d_model: int, num_heads: int, depth: int, num_queries: int,
                 mlp_ratio: float = 4.0, attn_dropout: float = 0.0, dropout: float = 0.1,
                 num_classes: int = 5):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.query_embed = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList([CrossAttnDecoderBlock(d_model, num_heads, mlp_ratio, attn_dropout, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)  # per-query class scores

    @staticmethod
    def _pool_logsumexp(S: torch.Tensor) -> torch.Tensor:
        # S: [B,Q,K] → [B,K]
        return torch.logsumexp(S, dim=1)

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # patch_tokens: [B, N, D] (CLS removed)
        B, N, D = patch_tokens.shape
        q = self.query_embed.unsqueeze(0).expand(B, self.num_queries, D).contiguous()  # [B,Q,D]
        x = patch_tokens
        for blk in self.blocks:
            q = blk(q, x, key_padding_mask)  # [B,Q,D]
        q = self.norm(q)
        S = self.readout(q)                   # [B,Q,K]
        logits = self._pool_logsumexp(S)      # [B,K]
        return logits

# -----------------------------------------------------------------------------
# Selector loader (rebuilds v2 architecture from best.pt)
# -----------------------------------------------------------------------------
@torch.no_grad()
def load_selector(best_pt_path: str, d_model: int, num_heads_hint: Optional[int], num_buckets: int, device: torch.device) -> CrossAttnMultiQueryClassifier:
    blob = torch.load(best_pt_path, map_location="cpu")
    sd: Dict[str, torch.Tensor] = blob.get("state_dict", blob)

    # infer depth and num_queries and classes from state_dict keys
    depth = 0
    for k in sd.keys():
        if k.startswith("blocks."):
            try:
                i = int(k.split(".")[1])
                depth = max(depth, i + 1)
            except Exception:
                pass
    if "query_embed" not in sd or ("readout.weight" not in sd and "readout.bias" not in sd):
        raise RuntimeError("Checkpoint does not look like a v2 selector (missing query_embed/readout).")
    num_queries = int(sd["query_embed"].shape[0])
    # Linear: [K, D] so first dim is num_classes
    num_classes = int(sd.get("readout.weight", torch.empty(0, d_model)).shape[0] or sd["readout.bias"].shape[0])

    # pick a reasonable num_heads (must divide d_model). Default 6.
    nh = num_heads_hint or 6
    if d_model % nh != 0:
        # fall back to a divisor of d_model
        for cand in (8, 4, 3, 2, 1):
            if d_model % cand == 0:
                nh = cand
                break
        logger.warning(f"Adjusted num_heads to {nh} to divide d_model={d_model}.")

    model = CrossAttnMultiQueryClassifier(
        d_model=d_model,
        num_heads=nh,
        depth=max(1, depth),
        num_queries=num_queries,
        num_classes=num_classes,
        mlp_ratio=4.0,
        attn_dropout=0.0,
        dropout=0.1,
    ).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        logger.warning(f"Missing keys when loading selector: {sorted(missing)[:6]}{'...' if len(missing)>6 else ''}")
    if unexpected:
        logger.warning(f"Unexpected keys when loading selector: {sorted(unexpected)[:6]}{'...' if len(unexpected)>6 else ''}")
    if num_classes != num_buckets:
        raise ValueError(f"Bucket count mismatch: checkpoint has {num_classes} classes, "
                         f"but --mpx_buckets has {num_buckets}. Make them match.")
    model.eval()
    return model

# -----------------------------------------------------------------------------
# Helper: dataset construction (reuses adapters from your benchmark code)
# -----------------------------------------------------------------------------

def _build_rows(adapter, dataset_name: str, image_root: str, test_json: str) -> List[SampleRow]:
    raw = adapter.load_dataset(test_json)
    rows: List[SampleRow] = []
    for item in raw:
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

# -----------------------------------------------------------------------------
# Percentile helper for summaries
# -----------------------------------------------------------------------------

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

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Dataset + VLM model
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL")
    p.add_argument("--image_path", type=str, required=True)
    p.add_argument("--test_json", type=str, required=True)
    p.add_argument("--test_name", type=str, required=True)
    p.add_argument("--dataset_name", type=str, default="screenspot", choices=["screenspot", "screenspot_v2", "screenspot_pro"])
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--benchmark_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)

    # Buckets / selector
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8", help="Comma-separated MPX buckets. MUST match training buckets.")
    p.add_argument("--best_pt", type=str, required=True, help="Path to best.pt saved by train.py")

    # Backbone + preprocessing
    p.add_argument("--dinov3_id", type=str, default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--selector-num-heads", type=int, default=None, help="Override the number of attention heads used at train time (default=6).")

    # Caching (optional; good for repeated evals)
    p.add_argument("--cache-dir", type=str, default=None, help="Directory to cache DINO tokens (optional).")

    return p

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = build_argparser().parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Please run on a machine with an available CUDA device.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    bucket_list = [float(x) for x in args.mpx_buckets.split(",") if x.strip()]
    num_buckets = len(bucket_list)

    # Output dirs
    out_dir = ensure_dir(args.output_dir) if args.output_dir else ensure_dir(os.path.join(args.model_path, "infer"))
    run_dir = ensure_dir(os.path.join(out_dir, f"selector_run_{args.test_name}"))
    per_item_path = os.path.join(run_dir, f"selector_results_{args.test_name}.jsonl")
    summary_path  = os.path.join(run_dir, f"selector_summary_{args.test_name}.json")
    tmp_img_dir   = ensure_dir(os.path.join(run_dir, "_tmp_resized"))

    # Dataset
    adapter = get_dataset_adapter(args.dataset_name)
    rows = _build_rows(adapter, args.dataset_name, args.image_path, args.test_json)
    if not rows:
        logger.warning("No valid samples to process.")
        return

    # VLM
    vlm_model, vlm_processor = load_model_and_processors(args.model_path)
    device = next(vlm_model.parameters()).device

    # DINO + selector
    extractor = Dinov3PatchExtractor(args.dinov3_id, device=device, freeze=True)
    selector = load_selector(args.best_pt, d_model=extractor.embed_dim, num_heads_hint=args.selector_num_heads, num_buckets=num_buckets, device=device)

    # Optional very simple on-disk token cache (single-image granularity)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _tokens_from_image_path(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (patch_tokens[B=1,N,D], key_padding_mask[B=1,N]) on device."""
        if cache_dir:
            key = (cache_dir / (Path(path).stem + ".pt"))
            if key.exists():
                obj = torch.load(key, map_location="cpu")
                toks = obj["tokens"];  # [1+N,D]
            else:
                with Image.open(path) as im:
                    out = extractor.forward_tokens_one(im)
                toks = out["tokens"].detach().cpu()
                torch.save({"tokens": toks}, key)
        else:
            with Image.open(path) as im:
                out = extractor.forward_tokens_one(im)
            toks = out["tokens"].detach().cpu()
        # drop CLS, build mask (all valid since single item, no batch padding here)
        ptoks = toks[1:, :].unsqueeze(0).to(device)
        mask  = torch.ones(1, ptoks.shape[1], dtype=torch.bool, device=device)
        return ptoks, mask

    # Metrics accumulators
    per_item_lat_feat: List[float] = []
    per_item_lat_sel:  List[float] = []
    per_item_lat_model:List[float] = []
    per_item_lat_e2e:  List[float] = []
    successes = 0

    # Baseline (raw image, no selector/resize) + deltas
    per_item_lat_baseline_model: List[float] = []
    model_deltas_vs_baseline: List[float] = []         # (our VLM - baseline VLM)
    e2e_deltas_vs_baseline: List[float] = []           # (our E2E  - baseline E2E)
    successes_base = 0

    # Iterate
    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in rows:
            # 1) DINO features (patch tokens)
            t0 = time.perf_counter()
            ptoks, key_mask = _tokens_from_image_path(r.image_path)
            feat_secs = time.perf_counter() - t0
            per_item_lat_feat.append(feat_secs)

            # 2) Selector forward → pick bucket
            t1 = time.perf_counter()
            with torch.no_grad():
                logits = selector(ptoks, key_mask)   # [1, num_buckets]
                idx = int(torch.argmax(logits, dim=-1)[0].item())
                probs = torch.softmax(logits.float(), dim=-1)[0].tolist()
            sel_secs = time.perf_counter() - t1
            per_item_lat_sel.append(sel_secs)

            chosen_bucket = float(bucket_list[idx if idx < len(bucket_list) else -1])

            # Baseline: VLM on the *raw* image (no selector, no resize)
            base_rec = run_vlm_once(
                model=vlm_model,
                processor=vlm_processor,
                device=device,
                image_path=r.image_path,
                instruction=r.instruction,
                max_new_tokens=args.max_new_tokens,
                orig_w=r.orig_w,
                orig_h=r.orig_h,
                gt_xyxy_original=r.gt_xyxy_original,
                dataset_name=args.dataset_name,
            )
            baseline_model_secs = float(base_rec.get("latency_s", 0.0))
            baseline_success = bool(base_rec.get("success", False))
            baseline_e2e_secs = baseline_model_secs  # no selector in the baseline
            per_item_lat_baseline_model.append(baseline_model_secs)
            successes_base += int(baseline_success)

            # 3) Resize → VLM
            resized_path, (ow, oh), (nw, nh), was_resized = resize_to_mpx(
                r.image_path, out_dir=tmp_img_dir, target_mpx=chosen_bucket, tolerance=0.1
            )
            if resized_path is None:
                resized_path = r.image_path

            vlm_rec = run_vlm_once(
                model=vlm_model,
                processor=vlm_processor,
                device=device,
                image_path=resized_path,
                instruction=r.instruction,
                max_new_tokens=args.max_new_tokens,
                orig_w=r.orig_w,
                orig_h=r.orig_h,
                gt_xyxy_original=r.gt_xyxy_original,
                dataset_name=args.dataset_name,
            )

            model_secs = float(vlm_rec.get("latency_s", 0.0))
            success = bool(vlm_rec.get("success", False))
            successes += int(success)

            e2e_secs = feat_secs + sel_secs + model_secs
            per_item_lat_model.append(model_secs)
            per_item_lat_e2e.append(e2e_secs)
            # Deltas versus baseline
            model_delta = model_secs - baseline_model_secs
            e2e_delta = e2e_secs - baseline_e2e_secs
            model_deltas_vs_baseline.append(model_delta)
            e2e_deltas_vs_baseline.append(e2e_delta)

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
                "baseline_model_latency_s": baseline_model_secs,
                "baseline_end_to_end_latency_s": baseline_e2e_secs,
                "baseline_success": baseline_success,
                # Deltas vs baseline
                "model_latency_delta_vs_baseline_s": model_delta,
                "end_to_end_latency_delta_vs_baseline_s": e2e_delta,
                "accuracy_delta_vs_baseline": int(success) - int(baseline_success),
                "dataset_name": args.dataset_name,
                "pred_point_model_pixels": vlm_rec.get("pred_point_model_pixels"),
                "gt_bbox_xyxy_model": vlm_rec.get("gt_bbox_xyxy_model"),
                "dist_to_gt_center_pixels": vlm_rec.get("dist_to_gt_center_pixels"),
                "raw_model_output": vlm_rec.get("raw_model_output", ""),
                "selector_feature_type": "dinov3_patch_tokens",
            }
            out_f.write(json.dumps(rec) + "\n")

    # Summary
    n_items = len(rows)
    acc = successes / max(1, n_items)
    base_acc = successes_base / max(1, n_items)
    summary = {
        "n_items": n_items,
        "acc": acc,
        "baseline_acc": base_acc,
        "acc_delta_vs_baseline": acc - base_acc,
        "selector_feature_latency_s_p50": percentile(per_item_lat_feat, 50),
        "selector_feature_latency_s_p90": percentile(per_item_lat_feat, 90),
        "selector_inference_latency_s_p50": percentile(per_item_lat_sel, 50),
        "selector_inference_latency_s_p90": percentile(per_item_lat_sel, 90),
        "model_latency_s_p50": percentile(per_item_lat_model, 50),
        "model_latency_s_p90": percentile(per_item_lat_model, 90),
        "baseline_model_latency_s_p50": percentile(per_item_lat_baseline_model, 50),
        "baseline_model_latency_s_p90": percentile(per_item_lat_baseline_model, 90),
        "model_latency_delta_vs_baseline_s_p50": percentile(model_deltas_vs_baseline, 50),
        "model_latency_delta_vs_baseline_s_p90": percentile(model_deltas_vs_baseline, 90),
        "end_to_end_latency_s_p50": percentile(per_item_lat_e2e, 50),
        "end_to_end_latency_s_p90": percentile(per_item_lat_e2e, 90),
        "end_to_end_latency_delta_vs_baseline_s_p50": percentile(e2e_deltas_vs_baseline, 50),
        "end_to_end_latency_delta_vs_baseline_s_p90": percentile(e2e_deltas_vs_baseline, 90),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Wrote per-item results to: {per_item_path}")
    logger.info(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
