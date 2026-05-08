"""
Dynamic-Resizer Selector — unified, standalone pipeline

What this script does (end-to-end):
1) Feature extraction (GPU-accelerated where it helps) from one or more datasets.
   - NO smart-resize metadata is used anymore (sr_width/sr_height/... removed).
   - We time each feature *group* so you can price latency.
   - We write one features.jsonl per dataset + a latency summary JSON/CSV.

2) Model training (MLP) with 5-fold CV by default.
   - Objective: choose one of 5 buckets; "correct" means selecting any valid bucket,
     and we prefer smaller buckets via a latency-tie-break inside the target.
   - Defaults match your provided good settings (but all knobs are configurable).

3) Latency-aware feature *group* search
   - We search over DROP-sets of feature GROUPS (not single features) because latency
     is incurred at group granularity (e.g., computing gradients yields all gradient
     features "for free"). We greedily remove groups while keeping accuracy within
     ≤ 1% absolute of the best observed accuracy and minimizing total extraction cost.
   - Final report lists the Pareto-best subset and expected extraction cost.

Assumptions / Notes
- Images are PNG (change the glob if needed).
- We only use original width/height (and derived megapixels/aspect_ratio) — no
  smart-resize meta is emitted or consumed.
- UIGraph features are the most expensive; we keep them efficient but measurable.
- An NVIDIA GPU (e.g., A100) is used for heavy ops (Sobel, FFT) when available.
- Python 3.9+, PyTorch, Pillow, NumPy required. SciPy NOT required.

------------------------------------------------------------
USAGE
------------------------------------------------------------

# File with alternating two lines per dataset:
#   line 1: path/to/collated.jsonl
#   line 2: path/to/images_root_dir
PAIRS_TXT=./datasets.txt

# Run everything (extract -> train -> latency-aware search)
python dynamic_resizer_pipeline.py \
  --mode auto \
  --pairs_file "$PAIRS_TXT" \
  --out_dir runs/exp01

# Or run stages manually:
python dynamic_resizer_pipeline.py --mode extract --pairs_file "$PAIRS_TXT" --out_dir runs/exp01
python dynamic_resizer_pipeline.py --mode train   --pairs_file "$PAIRS_TXT" --out_dir runs/exp01

# Hyperparameters (defaults set to your “decent” config):
--mlp_layers 256,128 \
--lr 0.001 --weight_decay 0.0002 \
--ranking_weight 0.25 \
--batch_size 128 \
--latency_tiebreak_strength 0.2 \
--n_folds 5

# Feature-extraction knobs (safe defaults shown):
--uigraph_grid 14x14 --uigraph_quantile 0.15 \
--processing_max_megapixels 6.0   # cap internal compute resolution for speed (NOT emitted as a feature)

Outputs (in out_dir):
- features_ds{K}.jsonl                 (per-image features + per-group latency)
- latency_summary_ds{K}.json           (group & feature mean/std latencies)
- features_list.txt                    (auto-generated list of all features.jsonl for training)
- training/...
  - fold_* dirs with metrics + best ckpt
  - cv_metrics.json
  - search_report.json (selected feature groups and expected cost)

------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.optim as optim

ImageFile.LOAD_TRUNCATED_IMAGES = True

# --------------------------
# Utilities
# --------------------------

def ensure_dir(p: str | Path) -> Path:
    pp = Path(p)
    pp.mkdir(parents=True, exist_ok=True)
    return pp

def timer_ms() -> float:
    return time.perf_counter() * 1000.0

def rel_image_id(root: str, path: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")

def collect_images(root: str, exts=(".png", ".jpg", ".jpeg")) -> List[str]:
    paths = []
    for ext in exts:
        paths.extend(glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    return sorted(paths)

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

# --------------------------
# GPU helpers
# --------------------------

def pick_device(user: str | None = None) -> torch.device:
    if user:
        return torch.device(user)
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def to_gray_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    """Convert PIL to torch float32 tensor in [0,1], shape (1,1,H,W)."""
    g = img.convert("L")
    arr = np.asarray(g, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # 1x1xHxW
    return t.to(device)

def maybe_downscale_for_compute(img: Image.Image, max_megapixels: float | None) -> Image.Image:
    """Optionally downscale *for compute only* (NOT emitted as a feature)."""
    if not max_megapixels or max_megapixels <= 0:
        return img
    w, h = img.size
    mpx = (w * h) / 1e6
    if mpx <= max_megapixels:
        return img
    scale = math.sqrt(max_megapixels / mpx)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), resample=Image.BILINEAR)

# --------------------------
# Feature groups (latency is priced per group)
# --------------------------

GRAD_FEATURES = ["grad_mean", "grad_var", "edge_frac_t1", "edge_frac_t2"] + [f"orient_bin_{i}" for i in range(8)]
FREQ_FEATURES  = ["hf_ratio", "spectral_entropy"]
ENTR_FEATURES  = ["img_entropy", "img_std", "dyn_range"]
# UIG features identical to your prior extractor, but optimized a bit
UIG_FEATURES = [
    "uig_num_components", "uig_largest_comp_size_patches", "uig_largest_comp_frac",
    "uig_comp_size_mean", "uig_comp_size_median", "uig_comp_size_std",
    "uig_comp_size_p10", "uig_comp_size_p50", "uig_comp_size_p90",
    "uig_singleton_frac", "uig_total_edges", "uig_merged_edges", "uig_merge_frac",
    "uig_edge_cuts", "uig_edge_cut_frac", "uig_label_entropy",
]

META_FEATURES  = ["width", "height", "megapixels", "aspect_ratio"]  # cheap; always available

FEATURE_GROUPS: Dict[str, List[str]] = {
    "meta": META_FEATURES,
    "grad": GRAD_FEATURES,
    "freq": FREQ_FEATURES,
    "entropy": ENTR_FEATURES,
    "uig": UIG_FEATURES,
}

# Build reverse map
FEATURE_TO_GROUP = {f: g for g, lst in FEATURE_GROUPS.items() for f in lst}

# --------------------------
# GPU-accelerated primitives
# --------------------------

def sobel_mag(t: torch.Tensor) -> torch.Tensor:
    """Compute Sobel magnitude for 1x1xHxW tensor on the current device."""
    # Sobel kernels
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=torch.float32, device=t.device).view(1,1,3,3)
    ky = torch.tensor([[ 1,  2,  1],
                       [ 0,  0,  0],
                       [-1, -2, -1]], dtype=torch.float32, device=t.device).view(1,1,3,3)
    gx = nn.functional.conv2d(t, kx, padding=1)
    gy = nn.functional.conv2d(t, ky, padding=1)
    mag = torch.hypot(gx, gy)
    return mag

def gradient_features_tensor(gray: torch.Tensor) -> Dict[str, float]:
    mag = sobel_mag(gray)
    m = float(mag.mean().item())
    v = float(mag.var(unbiased=False).item())
    t1, t2 = 0.08, 0.16
    f1 = float((mag > t1).float().mean().item())
    f2 = float((mag > t2).float().mean().item())
    # orientation histogram: arctan2(gy, gx) weighted by mag; reuse convs
    # recompute gx, gy (small overhead) for clarity
    kx = torch.tensor([[1, 0, -1],[2, 0, -2],[1, 0, -1]], dtype=torch.float32, device=gray.device).view(1,1,3,3)
    ky = torch.tensor([[1, 2, 1],[0, 0, 0],[-1, -2, -1]], dtype=torch.float32, device=gray.device).view(1,1,3,3)
    gx = nn.functional.conv2d(gray, kx, padding=1)
    gy = nn.functional.conv2d(gray, ky, padding=1)
    ang = torch.atan2(gy, gx)  # 1x1xHxW in [-pi, pi]
    # 8-bin histogram over angle, weights=mag
    bins = torch.linspace(-math.pi, math.pi, 9, device=gray.device)
    hist = []
    for i in range(8):
        mask = (ang >= bins[i]) & (ang < bins[i+1])
        wsum = (mag * mask.float()).sum()
        hist.append(wsum)
    hist = torch.stack(hist)
    hist = (hist / (hist.sum() + 1e-6)).float().clamp_min(0.0)
    return {
        "grad_mean": m,
        "grad_var": v,
        "edge_frac_t1": f1,
        "edge_frac_t2": f2,
        **{f"orient_bin_{i}": float(hist[i].item()) for i in range(8)}
    }

def frequency_features_tensor(gray: torch.Tensor) -> Dict[str, float]:
    # torch.fft.rfft2 expects shape (..., H, W)
    x = gray[0,0]  # HxW
    F = torch.abs(torch.fft.rfft2(x))
    mid = F.shape[1] // 2
    low = float(F[:, :mid].mean().item() + 1e-6)
    high = float(F[:, mid:].mean().item() + 1e-6)
    hf_ratio = high / low
    P = F / (F.sum() + 1e-6)
    spec_ent = float(-(P * torch.log(P + 1e-6)).sum().item())
    return {"hf_ratio": hf_ratio, "spectral_entropy": spec_ent}

def entropy_contrast_tensor(gray: torch.Tensor) -> Dict[str, float]:
    x = gray[0,0]
    # 256-bin histogram (0..255)
    H = torch.histc((x * 255.0).clamp(0,255), bins=256, min=0, max=255)
    H = H / (H.sum() + 1e-6)
    img_ent = float(-(H * torch.log(H + 1e-6)).sum().item())
    std = float(x.std(unbiased=False).item())
    dr = float(x.max().item() - x.min().item())
    return {"img_entropy": img_ent, "img_std": std, "dyn_range": dr}

# --------------------------
# UIGraph (vectorized NumPy, priced as a group)
# --------------------------

class UnionFind:
    __slots__ = ("parent", "rank")
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)
    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x
    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        r = self.rank
        if r[ra] < r[rb]: self.parent[ra] = rb
        elif r[ra] > r[rb]: self.parent[rb] = ra
        else: self.parent[rb] = ra; r[ra] += 1

def uigraph_features_numpy(gray_np: np.ndarray, grid_h: int, grid_w: int, threshold: float | None, quantile: float) -> Dict[str, float]:
    H, W = gray_np.shape
    ph = max(1, H // grid_h); pw = max(1, W // grid_w)
    Hc = ph * grid_h; Wc = pw * grid_w
    g = gray_np[:Hc, :Wc]
    # Patch descriptors (mean, std, Sobel mean/std) per patch using vectorized ops
    g4 = g.reshape(grid_h, ph, grid_w, pw).swapaxes(1,2)  # (gh,gw,ph,pw)
    mean = g4.mean(axis=(2,3))
    std  = g4.std(axis=(2,3))
    # Gradients inside patches
    # Lightweight Sobel via convolution on each patch block-wise
    # Use numpy gradient approx (fast enough for patches)
    gy = np.gradient(g4, axis=2)
    gx = np.gradient(g4, axis=3)
    mag = np.hypot(gx, gy)
    gmean = mag.mean(axis=(2,3))
    gstd  = mag.std(axis=(2,3))
    desc = np.stack([mean, std, gmean, gstd], axis=-1).astype(np.float32)  # (gh,gw,4)

    gh, gw, _ = desc.shape
    to_lin = lambda i,j: i * gw + j
    uf = UnionFind(gh * gw)

    # Neighbor diffs (right and bottom)
    diffs = []
    # right edges
    a = desc[:, :-1, :]
    b = desc[:, 1:, :]
    diffs.append(np.linalg.norm(a - b, axis=-1).ravel())
    # bottom edges
    a = desc[:-1, :, :]
    b = desc[1:, :, :]
    diffs.append(np.linalg.norm(a - b, axis=-1).ravel())
    diffs = np.concatenate(diffs) if diffs else np.zeros(0, dtype=np.float32)
    total_edges = diffs.size
    if total_edges == 0:
        return {k: 0.0 for k in UIG_FEATURES}

    thr = float(np.quantile(diffs, quantile)) if threshold is None else float(threshold)

    # Union merges — scan neighbors once
    merged = 0
    # right
    for i in range(gh):
        for j in range(gw-1):
            if np.linalg.norm(desc[i,j] - desc[i,j+1]) <= thr:
                ai, bi = to_lin(i,j), to_lin(i, j+1)
                if uf.find(ai) != uf.find(bi):
                    uf.union(ai, bi); merged += 1
    # bottom
    for i in range(gh-1):
        for j in range(gw):
            if np.linalg.norm(desc[i,j] - desc[i+1,j]) <= thr:
                ai, bi = to_lin(i,j), to_lin(i+1, j)
                if uf.find(ai) != uf.find(bi):
                    uf.union(ai, bi); merged += 1

    roots = np.array([uf.find(x) for x in range(gh*gw)], dtype=np.int32)
    uniq, inv = np.unique(roots, return_inverse=True)
    labels = inv.reshape(gh, gw)
    counts = np.bincount(inv, minlength=uniq.size)
    num_components = int(uniq.size)
    largest = int(counts.max()) if counts.size else 0
    largest_frac = float(largest) / float(gh*gw)
    # edge cuts
    cuts = 0
    cuts += (labels[:, :-1] != labels[:, 1:]).sum()
    cuts += (labels[:-1, :] != labels[1:, :]).sum()
    edge_cuts = int(cuts)
    edge_cut_frac = float(edge_cuts) / float(total_edges) if total_edges else 0.0
    merge_frac = float(merged) / float(total_edges) if total_edges else 0.0
    p = counts / (counts.sum() + 1e-12)
    label_entropy = float(-(p * np.log(p + 1e-12)).sum())

    sizes = counts.astype(np.float32)
    q10 = float(np.quantile(sizes, 0.10)) if sizes.size > 0 else 0.0
    q50 = float(np.quantile(sizes, 0.50)) if sizes.size > 0 else 0.0
    q90 = float(np.quantile(sizes, 0.90)) if sizes.size > 0 else 0.0
    singleton_frac = float((sizes == 1).mean()) if sizes.size > 0 else 0.0

    return {
        "uig_num_components": float(num_components),
        "uig_largest_comp_size_patches": float(largest),
        "uig_largest_comp_frac": float(largest_frac),
        "uig_comp_size_mean": float(sizes.mean() if sizes.size > 0 else 0.0),
        "uig_comp_size_median": float(np.median(sizes) if sizes.size > 0 else 0.0),
        "uig_comp_size_std": float(sizes.std() if sizes.size > 1 else 0.0),
        "uig_comp_size_p10": q10,
        "uig_comp_size_p50": q50,
        "uig_comp_size_p90": q90,
        "uig_singleton_frac": singleton_frac,
        "uig_total_edges": float(edge_cuts + merged),
        "uig_merged_edges": float(merged),
        "uig_merge_frac": float(merge_frac),
        "uig_edge_cuts": float(edge_cuts),
        "uig_edge_cut_frac": float(edge_cut_frac),
        "uig_label_entropy": float(label_entropy),
    }

# --------------------------
# Feature extraction (per image)
# --------------------------

@dataclass
class ExtractConfig:
    device: str = "cuda"     # "cuda" or "cpu"
    uigraph_grid_h: int = 14
    uigraph_grid_w: int = 14
    uigraph_threshold: float | None = None
    uigraph_quantile: float = 0.15
    processing_max_megapixels: float = 6.0  # for internal compute only; set 0 to disable

def extract_features_for_image(img: Image.Image, meta_w: int, meta_h: int, cfg: ExtractConfig) -> Tuple[Dict[str,float], Dict[str,float]]:
    """
    Returns (features, group_latency_ms).
    Features include META + GRAD + FREQ + ENTR + UIG (depending on groups computed).
    """
    group_times: Dict[str, float] = {}
    feats: Dict[str, float] = {}

    # META (negligible latency, but we time it anyway to be explicit)
    t0 = timer_ms()
    width, height = meta_w, meta_h
    feats.update({
        "width": float(width),
        "height": float(height),
        "megapixels": float((width * height) / 1e6),
        "aspect_ratio": float(width / height) if height > 0 else 0.0,
    })
    group_times["meta"] = timer_ms() - t0

    # Prepare gray tensor (maybe downscaled for compute)
    dev = pick_device(cfg.device)
    t0 = timer_ms()
    im_proc = maybe_downscale_for_compute(img, cfg.processing_max_megapixels)
    gray = to_gray_tensor(im_proc, dev)
    prep_ms = timer_ms() - t0

    # GRAD
    t0 = timer_ms()
    feats.update(gradient_features_tensor(gray))
    group_times["grad"] = timer_ms() - t0

    # FREQ
    t0 = timer_ms()
    feats.update(frequency_features_tensor(gray))
    group_times["freq"] = timer_ms() - t0

    # ENTROPY/CONTRAST
    t0 = timer_ms()
    feats.update(entropy_contrast_tensor(gray))
    group_times["entropy"] = timer_ms() - t0

    # UIG (CPU numpy — measured distinctly; this is the heavy part)
    t0 = timer_ms()
    gray_np = gray.detach().float().cpu().numpy()[0,0]
    feats.update(uigraph_features_numpy(
        gray_np,
        grid_h=cfg.uigraph_grid_h,
        grid_w=cfg.uigraph_grid_w,
        threshold=cfg.uigraph_threshold,
        quantile=cfg.uigraph_quantile,
    ))
    group_times["uig"] = timer_ms() - t0

    # Add prep overhead into a virtual group so it's visible (doesn't count as a feature)
    group_times["prep_overhead"] = prep_ms

    return feats, group_times

# --------------------------
# Extraction driver
# --------------------------

def read_pairs_file(pairs_file: str) -> List[Tuple[str, str]]:
    """
    Read alternating lines: collated.jsonl, images_root.
    Returns list of (collated, images_root).
    """
    with open(pairs_file, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if len(lines) % 2 != 0:
        raise ValueError("--pairs_file must contain pairs of lines (collated.jsonl, images_root)")
    return list(zip(lines[0::2], lines[1::2]))

def extract_stage(pairs_file: str, out_dir: str, cfg: ExtractConfig) -> List[str]:
    """
    For each dataset (pair), extract features and write a features_jsonl.
    Returns list of features_jsonl paths in dataset order.
    """
    out = []
    pairs = read_pairs_file(pairs_file)
    for ds_idx, (collated, images_root) in enumerate(pairs, 1):
        print(f"[Extract] Dataset {ds_idx}: images_root={images_root}")
        paths = collect_images(images_root)
        if not paths:
            print(f"  No images found under: {images_root}")
            continue

        ds_dir = ensure_dir(Path(out_dir) / f"ds_{ds_idx:02d}")
        feat_path = ds_dir / "features.jsonl"
        latcsv_path = ds_dir / "latency_per_image.csv"
        lat_summary_path = ds_dir / "latency_summary.json"

        # Per-group latency accumulators
        group_buckets: Dict[str, List[float]] = {"meta": [], "grad": [], "freq": [], "entropy": [], "uig": [], "prep_overhead": []}

        with open(feat_path, "w", encoding="utf-8") as fout, open(latcsv_path, "w", newline="", encoding="utf-8") as fcsv:
            w = csv.writer(fcsv)
            w.writerow(["image_id", "meta_ms", "grad_ms", "freq_ms", "entropy_ms", "uig_ms", "prep_overhead_ms", "total_ms"])
            for p in paths:
                try:
                    with Image.open(p) as im:
                        w0, h0 = im.size
                        feats, group_times = extract_features_for_image(im, w0, h0, cfg)
                        total_ms = sum(group_times.get(k, 0.0) for k in ["meta", "grad", "freq", "entropy", "uig"]) + group_times.get("prep_overhead", 0.0)

                        # accumulate latencies
                        for k in group_buckets:
                            group_buckets[k].append(float(group_times.get(k, 0.0)))

                        rec = {
                            "image_id": rel_image_id(images_root, p),
                            # geometry meta (simple features)
                            **{k: feats[k] for k in META_FEATURES},
                            # features
                            "features": {k: feats[k] for k in (set(feats.keys()) - set(META_FEATURES))},
                            # latency accounting
                            "latency_ms": group_times | {"total": float(total_ms)},
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        w.writerow([rec["image_id"],
                                    f"{group_times.get('meta', 0.0):.3f}",
                                    f"{group_times.get('grad', 0.0):.3f}",
                                    f"{group_times.get('freq', 0.0):.3f}",
                                    f"{group_times.get('entropy', 0.0):.3f}",
                                    f"{group_times.get('uig', 0.0):.3f}",
                                    f"{group_times.get('prep_overhead', 0.0):.3f}",
                                    f"{total_ms:.3f}"])
                except Exception as e:
                    print(f"  Failed: {p} -> {e}")

        # Summarize latencies
        summary = {}
        for g, lst in group_buckets.items():
            arr = np.array(lst, dtype=np.float32)
            summary[g] = {
                "mean_ms": float(arr.mean()) if arr.size else 0.0,
                "std_ms": float(arr.std()) if arr.size else 0.0,
                "p50_ms": float(np.percentile(arr, 50)) if arr.size else 0.0,
                "p90_ms": float(np.percentile(arr, 90)) if arr.size else 0.0,
            }
        with open(lat_summary_path, "w", encoding="utf-8") as fsum:
            json.dump(summary, fsum, indent=2)
        print(f"  -> Wrote {feat_path} and latency summaries.")
        out.append(str(feat_path))

    # Write a convenience listfile for training stage
    with open(Path(out_dir) / "features_list.txt", "w", encoding="utf-8") as f:
        for (collated, _), feat in zip(read_pairs_file(pairs_file), out):
            f.write(collated + "\n")
            f.write(feat + "\n")
    return out

# --------------------------
# Stage-1 reuse check (skip extract if already done)
# --------------------------

def check_stage1_complete(pairs_file: str, out_dir: Path) -> Tuple[bool, List[str], List[str]]:
    """
    Returns (done, features_paths, collated_paths).
    'done' is True only if every dataset listed in pairs_file has a non-empty
    ds_XX/features.jsonl and a latency_summary.json under out_dir.
    Also (re)writes features_list.txt to match the discovered artifacts.
    """
    pairs = read_pairs_file(pairs_file)
    n = len(pairs)
    features_paths: List[str] = []
    collated_paths: List[str] = []
    for i in range(1, n + 1):
        ds_dir = out_dir / f"ds_{i:02d}"
        feat = ds_dir / "features.jsonl"
        lat  = ds_dir / "latency_summary.json"
        if not (feat.exists() and lat.exists()):
            return False, [], []
        try:
            if feat.stat().st_size <= 0:
                return False, [], []
        except Exception:
            return False, [], []
        features_paths.append(str(feat))
        collated_paths.append(pairs[i-1][0])
    # Keep features_list.txt consistent so train-only runs still work.
    flist = out_dir / "features_list.txt"
    with open(flist, "w", encoding="utf-8") as f:
        for collated, feat in zip(collated_paths, features_paths):
            f.write(collated + "\n")
            f.write(feat + "\n")
    return True, features_paths, collated_paths

# --------------------------
# Target building (accuracy-first with latency tiebreak)
# --------------------------

BUCKETS = [1.0, 2.0, 4.0, 6.0, 8.0]
BUCKET_KEYS = [f"{b:.1f}" for b in BUCKETS]

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    data.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
    return data

def build_targets_from_collated(rows: List[Dict[str, Any]], latency_tiebreak_strength: float) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        iid = r["image_id"]
        buckets = r.get("buckets", {})
        acc, lat = {}, {}
        for bkey in BUCKET_KEYS:
            info = buckets.get(bkey, {})
            a = info.get("acc", None)
            l = info.get("avg_latency_s", None)
            if a is not None:
                acc[bkey] = 1.0 if float(a) >= 0.5 else 0.0
            if l is not None:
                lat[bkey] = float(l)

        if lat:
            lvals = list(lat.values())
            lmin, lmax = min(lvals), max(lvals)
            denom = (lmax - lmin) if (lmax - lmin) > 1e-9 else 1.0
            norm_lat = {k: (v - lmin) / denom for k, v in lat.items()}
        else:
            norm_lat = {}

        y = []
        s = float(latency_tiebreak_strength)
        for bkey in BUCKET_KEYS:
            if bkey in acc:
                if acc[bkey] >= 1.0:
                    y_val = 1.0 - s * float(norm_lat.get(bkey, 0.0))
                    y_val = clamp(y_val, 0.0, 1.0)
                else:
                    y_val = 0.0
                y.append(y_val)
            else:
                y.append(float("nan"))

        out[iid] = {"targets": np.array(y, dtype=np.float32), "acc": acc, "norm_latency": norm_lat}
    return out

def read_features_table_multi(features_paths: List[str]) -> Tuple[Dict[str, Dict[str, float]], List[str]]:
    table: Dict[str, Dict[str, float]] = {}
    name_set = set()
    for di, p in enumerate(features_paths):
        rows = load_jsonl(p)
        for r in rows:
            rid = f"{di}::{r['image_id']}"
            feats = {}
            # META
            for k in META_FEATURES:
                feats[k] = float(r.get(k, 0.0))
            # GROUPED features inside r["features"]
            for k, v in r.get("features", {}).items():
                feats[k] = float(v)
                name_set.add(k)
            # Also keep META names in the set
            for k in META_FEATURES:
                name_set.add(k)
            table[rid] = feats
    feat_names = sorted(list(name_set))
    return table, feat_names

def build_targets_multi(collated_paths: List[str], latency_tiebreak_strength: float) -> Dict[str, Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    for di, p in enumerate(collated_paths):
        rows = load_jsonl(p)
        for r in rows:
            rr = dict(r)
            rr["image_id"] = f"{di}::{r['image_id']}"
            all_rows.append(rr)
    return build_targets_from_collated(all_rows, latency_tiebreak_strength)

# --------------------------
# MLP selector
# --------------------------

class MLPSelector(nn.Module):
    def __init__(self, input_dim: int, num_scales: int, hidden_layers: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True)]
            prev = h
        layers += [nn.Linear(prev, num_scales)]
        self.net = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def zscore_fit(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = X.mean(dim=0, keepdim=True)
    sigma = X.std(dim=0, keepdim=True).clamp_min(1e-8)
    return mu, sigma

def zscore_apply(X: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (X - mu) / sigma

def bce_masked_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom

def pairwise_ranking_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    B, K = logits.shape
    total = logits.new_tensor(0.0)
    count = 0
    for b in range(B):
        valid = mask[b] > 0.5
        if valid.sum() < 2: continue
        t = targets[b][valid]; g = logits[b][valid]
        t_i, t_j = t.unsqueeze(1), t.unsqueeze(0)
        g_i, g_j = g.unsqueeze(1), g.unsqueeze(0)
        cond = (t_i - t_j) > 1e-4
        if cond.any():
            diff = g_i - g_j
            loss_ij = (margin - diff).clamp_min(0.0)
            total = total + loss_ij[cond].mean()
            count += 1
    return total / count if count > 0 else logits.new_tensor(0.0)

def evaluate(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, M: torch.Tensor, device: torch.device, latency_tiebreak_strength: float) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        Xd = X.to(device)
        Yd = Y.to(device)
        Md = M.to(device)

        logits = model(Xd)
        masked = logits.clone()
        masked[Md == 0] = -1e9
        chosen = masked.argmax(dim=1)                  # on device

        masked_t = Yd.clone()
        masked_t[Md == 0] = -1e9
        oracle = masked_t.argmax(dim=1)                # on device

        valid_rows = (Md.sum(dim=1) > 0)
        acc_vs_oracle = (chosen[valid_rows] == oracle[valid_rows]).float().mean().item() if valid_rows.any() else 0.0

        # "Any correct" rate
        correct_mask = (Yd > 0.0) & (Md > 0.0)
        any_correct = correct_mask.any(dim=1)
        chosen_is_correct = torch.zeros_like(any_correct, dtype=torch.float32, device=device)
        if any_correct.any():
            chosen_is_correct = correct_mask[torch.arange(Yd.shape[0], device=device), chosen].float()
        val_correct_rate = (chosen_is_correct[any_correct].mean().item() if any_correct.any() else 0.0)

        # Latency over min among correct buckets (derived back from Y and s)
        s = max(1e-8, float(latency_tiebreak_strength))
        norm_lat_from_y = (1.0 - Yd).clamp_min(0.0) / s
        norm_lat_from_y = norm_lat_from_y.clamp(0.0, 1.0)
        big = torch.full_like(norm_lat_from_y, 1e9, device=device)
        masked_norm_lat = torch.where(correct_mask, norm_lat_from_y, big)
        min_correct_norm_lat, _ = masked_norm_lat.min(dim=1)
        chosen_norm_lat = norm_lat_from_y[torch.arange(Yd.shape[0], device=device), chosen]
        is_ok = (chosen_is_correct > 0.5)
        latency_over_min = chosen_norm_lat[is_ok] - min_correct_norm_lat[is_ok]
        val_latency_over_min_correct = latency_over_min.mean().item() if is_ok.any() else 0.0

        bce = bce_masked_with_logits(logits, Yd, Md).item()

        return {
            "val_correct_rate": val_correct_rate,
            "val_latency_over_min_correct": val_latency_over_min_correct,
            "val_acc_vs_oracle": acc_vs_oracle,
            "val_bce": bce,
        }

def make_kfold_splits(keys: List[str], n_folds: int, seed: int) -> List[Tuple[List[str], List[str]]]:
    rng = np.random.default_rng(seed)
    idx = np.array(keys)
    rng.shuffle(idx)
    n = len(idx)
    fold_sizes = [n // n_folds + (1 if i < (n % n_folds) else 0) for i in range(n_folds)]
    parts = []
    start = 0
    for fs in fold_sizes:
        parts.append(idx[start:start+fs].tolist())
        start += fs
    splits = []
    for i in range(n_folds):
        val_ids = parts[i]
        train_ids = [x for j, sl in enumerate(parts) if j != i for x in sl]
        splits.append((train_ids, val_ids))
    return splits

def tensorize_features(ids: List[str], feat_table: Dict[str, Dict[str, float]], feat_names: List[str]) -> Tuple[torch.Tensor, List[str]]:
    X, keep = [], []
    for i in ids:
        if i not in feat_table: continue
        X.append([float(feat_table[i].get(k, 0.0)) for k in feat_names])
        keep.append(i)
    return torch.tensor(X, dtype=torch.float32), keep

def tensorize_targets(ids: List[str], target_table: Dict[str, Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    Y, M, keep = [], [], []
    for i in ids:
        t = target_table.get(i)
        if t is None: continue
        y = t["targets"]
        mask = ~np.isnan(y)
        y = np.nan_to_num(y, nan=0.0)
        Y.append(y.tolist())
        M.append(mask.astype(np.float32).tolist())
        keep.append(i)
    return torch.tensor(Y, dtype=torch.float32), torch.tensor(M, dtype=torch.float32), keep

@dataclass
class TrainConfig:
    mlp_layers: List[int] = field(default_factory=lambda: [256, 128])
    lr: float = 1e-3
    weight_decay: float = 2e-4
    ranking_weight: float = 0.25
    batch_size: int = 128
    epochs: int = 25
    n_folds: int = 5
    seed: int = 42
    latency_tiebreak_strength: float = 0.2
    device: str = "cuda"

def train_evaluate_cv(feat_paths: List[str], collated_paths: List[str], include_feature_groups: Iterable[str], out_dir: str, tcfg: TrainConfig, eval_epochs: int | None = None) -> Tuple[Dict[str, float], List[str]]:
    """
    Train/evaluate with the selected feature groups across K-folds.
    Returns (cv_metrics, used_feature_names)
    """
    eval_epochs = eval_epochs if eval_epochs is not None else tcfg.epochs
    ensure_dir(out_dir)
    # Load features
    feat_table, all_feat_names = read_features_table_multi(feat_paths)
    # Decide which features are included
    include_feats = set()
    for g in include_feature_groups:
        include_feats.update(FEATURE_GROUPS[g])
    # Intersect with what's available (robustness)
    feat_names = sorted([f for f in all_feat_names if f in include_feats])

    # Build targets
    targets = build_targets_multi(collated_paths, tcfg.latency_tiebreak_strength)
    ids_all = sorted(set(feat_table.keys()) & set(targets.keys()))
    if not ids_all:
        raise RuntimeError("No overlapping image_ids between features and collated data.")

    splits = make_kfold_splits(ids_all, n_folds=tcfg.n_folds, seed=tcfg.seed)
    device = pick_device(tcfg.device)

    fold_metrics: List[Dict[str, float]] = []

    for fold_idx, (tr_ids, va_ids) in enumerate(splits, 1):
        Xtr, tr_ids = tensorize_features(tr_ids, feat_table, feat_names)
        Ytr, Mtr, tr_ids = tensorize_targets(tr_ids, targets)
        Xva, va_ids = tensorize_features(va_ids, feat_table, feat_names)
        Yva, Mva, va_ids = tensorize_targets(va_ids, targets)

        mu, sigma = zscore_fit(Xtr)
        Xtr = zscore_apply(Xtr, mu, sigma)
        Xva = zscore_apply(Xva, mu, sigma)

        model = MLPSelector(input_dim=Xtr.shape[1], num_scales=len(BUCKETS), hidden_layers=tcfg.mlp_layers).to(device)
        opt = optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)

        # Training
        for epoch in range(eval_epochs):
            model.train()
            idx = torch.randperm(Xtr.shape[0])
            for s in range(0, Xtr.shape[0], tcfg.batch_size):
                e = min(Xtr.shape[0], s + tcfg.batch_size)
                xb = Xtr[idx[s:e]].to(device)
                yb = Ytr[idx[s:e]].to(device)
                mb = Mtr[idx[s:e]].to(device)
                opt.zero_grad()
                logits = model(xb)
                loss = bce_masked_with_logits(logits, yb, mb) + tcfg.ranking_weight * pairwise_ranking_loss(logits, yb, mb)
                loss.backward()
                opt.step()

        met = evaluate(model, Xva, Yva, Mva, device=device, latency_tiebreak_strength=tcfg.latency_tiebreak_strength)
        fold_metrics.append(met)

    def agg(key: str) -> Tuple[float, float]:
        vals = [m.get(key, 0.0) for m in fold_metrics]
        return float(np.mean(vals)), (float(np.std(vals)) if len(vals) > 1 else 0.0)

    cv = {
        "n_folds": tcfg.n_folds,
        "val_correct_rate_mean": agg("val_correct_rate")[0],
        "val_correct_rate_std": agg("val_correct_rate")[1],
        "val_latency_over_min_correct_mean": agg("val_latency_over_min_correct")[0],
        "val_latency_over_min_correct_std": agg("val_latency_over_min_correct")[1],
        "val_acc_vs_oracle_mean": agg("val_acc_vs_oracle")[0],
        "val_acc_vs_oracle_std": agg("val_acc_vs_oracle")[1],
        "val_bce_mean": agg("val_bce")[0],
        "val_bce_std": agg("val_bce")[1],
        "used_groups": sorted(list(include_feature_groups)),
        "used_features": feat_names,
    }
    with open(Path(out_dir) / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cv, f, indent=2)
    return cv, feat_names

# --------------------------
# Latency-aware group search
# --------------------------

def load_latency_summaries(out_dir: str, n_datasets: int) -> Dict[str, float]:
    """
    Load per-dataset latency summaries and return mean group cost across datasets.
    Cost is computed for groups: meta, grad, freq, entropy, uig.
    """
    costs: Dict[str, List[float]] = {g: [] for g in ["meta", "grad", "freq", "entropy", "uig"]}
    for ds_idx in range(1, n_datasets + 1):
        p = Path(out_dir) / f"ds_{ds_idx:02d}" / "latency_summary.json"
        with open(p, "r", encoding="utf-8") as f:
            summary = json.load(f)
        for g in costs:
            costs[g].append(float(summary.get(g, {}).get("mean_ms", 0.0)))
    return {g: float(np.mean(v)) if v else 0.0 for g, v in costs.items()}

def total_group_cost(group_costs: Dict[str, float], selected_groups: Iterable[str]) -> float:
    return float(sum(group_costs.get(g, 0.0) for g in selected_groups if g in group_costs))

def latency_aware_search(feat_paths: List[str], collated_paths: List[str], out_dir: str, tcfg: TrainConfig, eval_epochs: int = 10, acc_tolerance: float = 0.01) -> Dict[str, Any]:
    """
    Greedy backward elimination over feature *groups*. We only remove a group if
    the new accuracy is within ≤ acc_tolerance of the best-so-far accuracy, and
    it reduces total estimated extraction latency.
    """
    pairs = read_pairs_file(args.pairs_file)
    group_cost = load_latency_summaries(out_dir, n_datasets=len(pairs))  # mean cost per group over datasets

    # Start with all groups
    current = set(FEATURE_GROUPS.keys())  # meta, grad, freq, entropy, uig
    report: Dict[str, Any] = {
        "steps": [],
        "group_cost_ms": group_cost,
        "acc_tolerance": acc_tolerance,
    }

    # Evaluate baseline (all groups)
    print("\n[Search] Baseline (all groups)...")
    base_metrics, used_feats = train_evaluate_cv(feat_paths, collated_paths, current, ensure_dir(Path(out_dir)/"training"/"baseline"), tcfg, eval_epochs=None)
    best_acc = base_metrics["val_correct_rate_mean"]
    best_set = set(current)
    best_cost = total_group_cost(group_cost, best_set)

    report["baseline"] = {"metrics": base_metrics, "total_cost_ms": best_cost, "groups": sorted(list(best_set))}

    improved = True
    while improved and len(current) > 1:
        improved = False
        candidates = []
        for g in sorted(current):
            if g == "meta":
                # meta is essentially free and very predictive; never drop it
                continue
            cand = current - {g}
            candidates.append((g, cand))

        if not candidates:
            break

        # Evaluate all single-group drops and pick the best latency reduction subject to accuracy constraint
        trial_results = []
        for drop_g, cand_set in candidates:
            print(f"[Search] Try dropping group: {drop_g}")
            cv, _ = train_evaluate_cv(feat_paths, collated_paths, cand_set, ensure_dir(Path(out_dir)/"training"/f"drop_{drop_g}"), tcfg, eval_epochs=eval_epochs)
            acc = cv["val_correct_rate_mean"]
            cost = total_group_cost(group_cost, cand_set)
            trial_results.append({"drop": drop_g, "acc": acc, "cost": cost, "groups": sorted(list(cand_set)), "cv": cv})

        # Keep those within tolerance
        within = [r for r in trial_results if r["acc"] >= (best_acc - acc_tolerance)]
        if within:
            # choose the one with min cost
            best_trial = min(within, key=lambda r: r["cost"])
            if best_trial["cost"] < best_cost - 1e-6:
                current = set(best_trial["groups"])
                best_cost = best_trial["cost"]
                best_acc = max(best_acc, best_trial["acc"])  # allow slight gain
                improved = True
                step = {"kept_groups": sorted(list(current)), "acc": best_trial["acc"], "cost": best_trial["cost"], "dropped": best_trial["drop"]}
                report["steps"].append(step)
                print(f"  -> ACCEPT drop {best_trial['drop']}: acc={best_trial['acc']:.4f}, cost={best_trial['cost']:.2f} ms")
            else:
                print("  No cost improvement within tolerance.")
        else:
            print("  All drops violate accuracy tolerance.")

    report["final"] = {"groups": sorted(list(current)), "total_cost_ms": best_cost, "best_acc": best_acc}

    with open(Path(out_dir) / "training" / "search_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report

# --------------------------
# CLI
# --------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified dynamic-resizer selector pipeline")
    ap.add_argument("--mode", choices=["extract", "train", "auto"], default="auto")
    ap.add_argument("--pairs_file", required=True, help="Text file with alternating lines per dataset: collated.jsonl then images_root.")
    ap.add_argument("--out_dir", required=True)

    # Extraction knobs
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--uigraph_grid", default="14x14", help="Format HxW, e.g. 14x14")
    ap.add_argument("--uigraph_quantile", type=float, default=0.15)
    ap.add_argument("--uigraph_threshold", type=float, default=None)
    ap.add_argument("--processing_max_megapixels", type=float, default=6.0, help="Cap internal compute resolution (0 to disable)")

    # Training knobs (defaults to your provided config)
    ap.add_argument("--mlp_layers", default="256,128")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=2e-4)
    ap.add_argument("--ranking_weight", type=float, default=0.25)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--latency_tiebreak_strength", type=float, default=0.2)

    # Search knobs
    ap.add_argument("--acc_tolerance", type=float, default=0.01, help="Max absolute accuracy drop vs best-so-far")
    ap.add_argument("--eval_epochs", type=int, default=10, help="Epochs during search trials (smaller = faster)")

    return ap.parse_args()

def main():
    global args
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)

    # Parse grid
    try:
        gh, gw = map(int, args.uigraph_grid.lower().replace("x", " ").split())
    except Exception:
        gh, gw = 14, 14

    # Build configs
    ecfg = ExtractConfig(
        device=args.device,
        uigraph_grid_h=gh, uigraph_grid_w=gw,
        uigraph_threshold=(None if args.uigraph_threshold is None else float(args.uigraph_threshold)),
        uigraph_quantile=float(args.uigraph_quantile),
        processing_max_megapixels=float(args.processing_max_megapixels),
    )
    tcfg = TrainConfig(
        mlp_layers=[int(x) for x in args.mlp_layers.split(",") if x.strip()],
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        ranking_weight=float(args.ranking_weight),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        n_folds=int(args.n_folds),
        seed=int(args.seed),
        latency_tiebreak_strength=float(args.latency_tiebreak_strength),
        device=args.device,
    )

    # Stage: extract
    if args.mode in ("extract", "auto"):
        print("\n=== STAGE 1: FEATURE EXTRACTION ===")
        done, features_paths, _ = check_stage1_complete(args.pairs_file, out_dir)
        if done:
            print("[Extract] Stage already complete for all datasets; skipping extraction.")
        else:
            features_paths = extract_stage(args.pairs_file, str(out_dir), ecfg)
            if not features_paths:
                print("No features extracted. Exiting.")
                return
    else:
        # Load from features_list.txt
        flist = Path(out_dir) / "features_list.txt"
        if not flist.exists():
            raise FileNotFoundError(f"{flist} not found; run --mode extract first or provide the same out_dir.")
        # lines alternate collated, features
        lines = [ln.strip() for ln in flist.read_text(encoding="utf-8").splitlines() if ln.strip()]
        collated_paths = lines[0::2]
        features_paths = lines[1::2]

    # Stage: train + search
    if args.mode in ("train", "auto"):
        print("\n=== STAGE 2: TRAIN (baseline) + LATENCY-AWARE SEARCH ===")
        # Resolve collated paths from pairs
        pairs = read_pairs_file(args.pairs_file)
        collated_paths = [c for (c, _) in pairs]

        # Baseline (all groups) saved under training/baseline by search
        search_report = latency_aware_search(features_paths, collated_paths, str(out_dir), tcfg, eval_epochs=args.eval_epochs, acc_tolerance=args.acc_tolerance)

        print("\nFinal selection:")
        print(json.dumps(search_report.get("final", {}), indent=2))

if __name__ == "__main__":
    main()
