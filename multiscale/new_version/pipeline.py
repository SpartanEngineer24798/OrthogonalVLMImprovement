#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simple Dynamic-Resizer Selector Pipeline (new collated format)

What this script does:

1) Feature extraction
   - For each dataset:
       - Reads collated.jsonl with fields like:
         {
           "img_path": "screenshot (1)",
           "id": "dp_000000003",
           "original_dimensions": [3264, 1836],
           "correct_dim_buckets": [1.0, 2.0, 6.0],
           "optimal_dim_bucket": 1.0,
           ...
         }
       - Finds the corresponding image under images_root
         (by matching img_path with any extension).
       - Extracts per-image features (meta, grad, freq, entropy, UIG)
       - Writes ds_XX/features.jsonl and ds_XX/latency_summary.json

2) Training (single pass, no K-fold, no validation)
   - Combines all datasets.
   - Builds targets over buckets [1.0, 2.0, 4.0, 6.0, 8.0] using:
       - correct_dim_buckets: multi-label positives
       - Bias toward smaller buckets:
           raw_weight(b) = 1 / b
           p(b) ~ raw_weight(b) for correct b, then normalized
       - This yields a soft target distribution over buckets.
   - Loss: soft cross-entropy with softmax logits versus this soft distribution.
   - Trains MLP for N epochs over all training points.

3) Outputs
   - out_dir/ds_XX/features.jsonl (from extraction stage)
   - out_dir/model.pt      (state dict + feature names + buckets)
   - out_dir/scaler.npz    (mean/std for z-score normalization)

There is deliberately NO validation / CV / metrics saved,
because benchmarking is assumed to happen elsewhere.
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
from typing import Any, Dict, List, Tuple
import torch.nn.functional as F

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ---------------------------------------------------------------------
# Buckets / constants
# ---------------------------------------------------------------------

BUCKETS = [1.0, 2.0, 4.0, 6.0, 8.0]
BUCKET_KEYS = [f"{b:.1f}" for b in BUCKETS]

META_FEATURES = ["width", "height", "megapixels", "aspect_ratio"]

GRAD_FEATURES = [
    "grad_mean", "grad_var", "edge_frac_t1", "edge_frac_t2",
    *[f"orient_bin_{i}" for i in range(8)]
]
FREQ_FEATURES = ["hf_ratio", "spectral_entropy"]
ENTR_FEATURES = ["img_entropy", "img_std", "dyn_range"]
UIG_FEATURES = [
    "uig_num_components", "uig_largest_comp_size_patches", "uig_largest_comp_frac",
    "uig_comp_size_mean", "uig_comp_size_median", "uig_comp_size_std",
    "uig_comp_size_p10", "uig_comp_size_p50", "uig_comp_size_p90",
    "uig_singleton_frac", "uig_total_edges", "uig_merged_edges", "uig_merge_frac",
    "uig_edge_cuts", "uig_edge_cut_frac", "uig_label_entropy",
]

FEATURE_GROUPS: Dict[str, List[str]] = {
    "meta": META_FEATURES,
    "grad": GRAD_FEATURES,
    "freq": FREQ_FEATURES,
    "entropy": ENTR_FEATURES,
    "uig": UIG_FEATURES,
}

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def ensure_dir(p: str | Path) -> Path:
    pp = Path(p)
    pp.mkdir(parents=True, exist_ok=True)
    return pp

def timer_ms() -> float:
    return time.perf_counter() * 1000.0

def pick_device(user: str | None = None) -> torch.device:
    if user:
        return torch.device(user)
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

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

# ---------------------------------------------------------------------
# Image / tensor helpers
# ---------------------------------------------------------------------

def to_gray_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    """Convert PIL to torch float32 tensor in [0,1], shape (1,1,H,W)."""
    g = img.convert("L")
    arr = np.asarray(g, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # 1 x 1 x H x W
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

# ---------------------------------------------------------------------
# Gradient / frequency / entropy features (GPU-accelerated)
# ---------------------------------------------------------------------

def sobel_mag(t: torch.Tensor) -> torch.Tensor:
    """Compute Sobel magnitude for 1x1xHxW tensor on the current device."""
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=torch.float32, device=t.device).view(1, 1, 3, 3)
    ky = torch.tensor([[ 1,  2,  1],
                       [ 0,  0,  0],
                       [-1, -2, -1]], dtype=torch.float32, device=t.device).view(1, 1, 3, 3)
    gx = F.conv2d(t, kx, padding=1)
    gy = F.conv2d(t, ky, padding=1)
    mag = torch.hypot(gx, gy)
    return mag

def gradient_features_tensor(gray: torch.Tensor) -> Dict[str, float]:
    mag = sobel_mag(gray)
    m = float(mag.mean().item())
    v = float(mag.var(unbiased=False).item())
    t1, t2 = 0.08, 0.16
    f1 = float((mag > t1).float().mean().item())
    f2 = float((mag > t2).float().mean().item())

    # orientation histogram
    kx = torch.tensor([[1, 0, -1],[2, 0, -2],[1, 0, -1]],
                      dtype=torch.float32, device=gray.device).view(1,1,3,3)
    ky = torch.tensor([[1, 2, 1],[0, 0, 0],[-1, -2, -1]],
                      dtype=torch.float32, device=gray.device).view(1,1,3,3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    ang = torch.atan2(gy, gx)  # in [-pi, pi]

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
        **{f"orient_bin_{i}": float(hist[i].item()) for i in range(8)},
    }

def frequency_features_tensor(gray: torch.Tensor) -> Dict[str, float]:
    x = gray[0, 0]  # H x W
    Fmag = torch.abs(torch.fft.rfft2(x))
    mid = Fmag.shape[1] // 2
    low = float(Fmag[:, :mid].mean().item() + 1e-6)
    high = float(Fmag[:, mid:].mean().item() + 1e-6)
    hf_ratio = high / low
    P = Fmag / (Fmag.sum() + 1e-6)
    spec_ent = float(-(P * torch.log(P + 1e-6)).sum().item())
    return {"hf_ratio": hf_ratio, "spectral_entropy": spec_ent}

def entropy_contrast_tensor(gray: torch.Tensor) -> Dict[str, float]:
    x = gray[0, 0]
    Hhist = torch.histc((x * 255.0).clamp(0, 255), bins=256, min=0, max=255)
    Hhist = Hhist / (Hhist.sum() + 1e-6)
    img_ent = float(-(Hhist * torch.log(Hhist + 1e-6)).sum().item())
    std = float(x.std(unbiased=False).item())
    dr = float(x.max().item() - x.min().item())
    return {"img_entropy": img_ent, "img_std": std, "dyn_range": dr}

# ---------------------------------------------------------------------
# UIGraph features (NumPy)
# ---------------------------------------------------------------------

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
        if ra == rb:
            return
        r = self.rank
        if r[ra] < r[rb]:
            self.parent[ra] = rb
        elif r[ra] > r[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            r[ra] += 1

def uigraph_features_numpy(gray_np: np.ndarray, grid_h: int, grid_w: int,
                           threshold: float | None, quantile: float) -> Dict[str, float]:
    H, W = gray_np.shape
    ph = max(1, H // grid_h)
    pw = max(1, W // grid_w)
    Hc = ph * grid_h
    Wc = pw * grid_w
    g = gray_np[:Hc, :Wc]

    g4 = g.reshape(grid_h, ph, grid_w, pw).swapaxes(1, 2)  # (gh, gw, ph, pw)
    mean = g4.mean(axis=(2, 3))
    std = g4.std(axis=(2, 3))

    gy = np.gradient(g4, axis=2)
    gx = np.gradient(g4, axis=3)
    mag = np.hypot(gx, gy)
    gmean = mag.mean(axis=(2, 3))
    gstd = mag.std(axis=(2, 3))

    desc = np.stack([mean, std, gmean, gstd], axis=-1).astype(np.float32)
    gh, gw, _ = desc.shape
    to_lin = lambda i, j: i * gw + j

    uf = UnionFind(gh * gw)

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

    merged = 0
    # right
    for i in range(gh):
        for j in range(gw - 1):
            if np.linalg.norm(desc[i, j] - desc[i, j+1]) <= thr:
                ai, bi = to_lin(i, j), to_lin(i, j+1)
                if uf.find(ai) != uf.find(bi):
                    uf.union(ai, bi)
                    merged += 1
    # bottom
    for i in range(gh - 1):
        for j in range(gw):
            if np.linalg.norm(desc[i, j] - desc[i+1, j]) <= thr:
                ai, bi = to_lin(i, j), to_lin(i+1, j)
                if uf.find(ai) != uf.find(bi):
                    uf.union(ai, bi)
                    merged += 1

    roots = np.array([uf.find(x) for x in range(gh * gw)], dtype=np.int32)
    uniq, inv = np.unique(roots, return_inverse=True)
    labels = inv.reshape(gh, gw)
    counts = np.bincount(inv, minlength=uniq.size)
    num_components = int(uniq.size)
    largest = int(counts.max()) if counts.size else 0
    largest_frac = float(largest) / float(gh * gw)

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

# ---------------------------------------------------------------------
# Feature extraction per image
# ---------------------------------------------------------------------

@dataclass
class ExtractConfig:
    device: str = "cuda"
    uigraph_grid_h: int = 14
    uigraph_grid_w: int = 14
    uigraph_threshold: float | None = None
    uigraph_quantile: float = 0.15
    processing_max_megapixels: float = 6.0  # for internal compute only

def extract_features_for_image(img: Image.Image,
                               meta_w: int,
                               meta_h: int,
                               cfg: ExtractConfig) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Returns (features, group_latency_ms).
    Features include META + GRAD + FREQ + ENTR + UIG.
    """
    group_times: Dict[str, float] = {}
    feats: Dict[str, float] = {}

    # META
    t0 = timer_ms()
    width, height = meta_w, meta_h
    feats.update({
        "width": float(width),
        "height": float(height),
        "megapixels": float((width * height) / 1e6),
        "aspect_ratio": float(width / height) if height > 0 else 0.0,
    })
    group_times["meta"] = timer_ms() - t0

    # Prepare gray tensor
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

    # ENTROPY
    t0 = timer_ms()
    feats.update(entropy_contrast_tensor(gray))
    group_times["entropy"] = timer_ms() - t0

    # UIG (CPU)
    t0 = timer_ms()
    gray_np = gray.detach().float().cpu().numpy()[0, 0]
    feats.update(uigraph_features_numpy(
        gray_np,
        grid_h=cfg.uigraph_grid_h,
        grid_w=cfg.uigraph_grid_w,
        threshold=cfg.uigraph_threshold,
        quantile=cfg.uigraph_quantile,
    ))
    group_times["uig"] = timer_ms() - t0

    group_times["prep_overhead"] = prep_ms
    return feats, group_times

# ---------------------------------------------------------------------
# Extraction driver
# ---------------------------------------------------------------------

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

def find_image_for_entry(images_root: str, img_path: str) -> str | None:
    """
    Given an images_root and img_path from collated.jsonl, try to locate the
    actual image file. We assume img_path is a relative name without extension
    (e.g. "screenshot (1)") or with extension. We search for any file whose
    stem matches img_path, under images_root.
    """
    root = Path(images_root)
    # If img_path already has an extension, try exact relative path
    if Path(img_path).suffix:
        candidate = root / img_path
        if candidate.exists():
            return str(candidate)
    # Fallback: search by stem
    stem = Path(img_path).stem
    pattern = str(root / "**" / f"{stem}.*")
    matches = glob(pattern, recursive=True)
    if not matches:
        return None
    return matches[0]

def extract_stage(pairs_file: str, out_dir: str, cfg: ExtractConfig) -> List[str]:
    out_paths: List[str] = []
    pairs = read_pairs_file(pairs_file)

    out_dir_path = ensure_dir(out_dir)
    feat_path = out_dir_path / "features.jsonl"
    latcsv_path = out_dir_path / "latency_per_image.csv"
    lat_summary_path = out_dir_path / "latency_summary.json"

    # Aggregate latency stats across all datasets so they are treated as one.
    group_buckets: Dict[str, List[float]] = {
        "meta": [], "grad": [], "freq": [], "entropy": [], "uig": [], "prep_overhead": []
    }

    with open(feat_path, "w", encoding="utf-8") as fout, \
         open(latcsv_path, "w", newline="", encoding="utf-8") as fcsv:
        wcsv = csv.writer(fcsv)
        wcsv.writerow([
            "id", "img_path",
            "meta_ms", "grad_ms", "freq_ms", "entropy_ms", "uig_ms",
            "prep_overhead_ms", "total_ms"
        ])

        for ds_idx, (collated_path, images_root) in enumerate(pairs, 1):
            print(f"[Extract] Dataset {ds_idx}: collated={collated_path}, images_root={images_root}")
            rows = load_jsonl(collated_path)
            if not rows:
                print(f"  No rows in collated: {collated_path}")
                continue

            for r in rows:
                sample_id = r.get("img_path")
                img_rel = r.get("img_path")
                if sample_id is None or img_rel is None:
                    continue

                img_full = find_image_for_entry(images_root, img_rel)
                if img_full is None:
                    print(f"  WARNING: could not find image for id={sample_id}, img_path={img_rel}")
                    continue

                try:
                    with Image.open(img_full) as im:
                        w0, h0 = im.size
                        feats, group_times = extract_features_for_image(im, w0, h0, cfg)
                        total_ms = sum(group_times.get(k, 0.0)
                                       for k in ["meta", "grad", "freq", "entropy", "uig"]) \
                                   + group_times.get("prep_overhead", 0.0)

                        for k in group_buckets:
                            group_buckets[k].append(float(group_times.get(k, 0.0)))

                        rec = {
                            "image_id": sample_id,  # IMPORTANT: match collated["id"]
                            **{k: feats[k] for k in META_FEATURES},
                            "features": {k: feats[k] for k in feats if k not in META_FEATURES},
                            "latency_ms": group_times | {"total": float(total_ms)},
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        wcsv.writerow([
                            sample_id, img_rel,
                            f"{group_times.get('meta', 0.0):.3f}",
                            f"{group_times.get('grad', 0.0):.3f}",
                            f"{group_times.get('freq', 0.0):.3f}",
                            f"{group_times.get('entropy', 0.0):.3f}",
                            f"{group_times.get('uig', 0.0):.3f}",
                            f"{group_times.get('prep_overhead', 0.0):.3f}",
                            f"{total_ms:.3f}",
                        ])
                except Exception as e:
                    print(f"  Failed to process image for id={sample_id}, img_path={img_rel}: {e}")

    # Latency summary over ALL datasets combined.
    summary: Dict[str, Dict[str, float]] = {}
    for g, lst in group_buckets.items():
        arr = np.array(lst, dtype=np.float32)
        summary[g] = {
            "mean_ms": float(arr.mean()) if arr.size else 0.0,
            "std_ms": float(arr.std()) if arr.size else 0.0,
            # p50 / p90 intentionally omitted to keep only basic stats.
        }
    with open(lat_summary_path, "w", encoding="utf-8") as fsum:
        json.dump(summary, fsum, indent=2)

    print(f"  -> Wrote combined {feat_path} and latency summaries.")
    out_paths.append(str(feat_path))
    return out_paths

# ---------------------------------------------------------------------
# Targets (new collated format, no latency; bias towards smaller bucket)
# ---------------------------------------------------------------------

def build_targets_from(collated_paths: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}

    for collated_path in collated_paths:
        rows = load_jsonl(collated_path)
        for r in rows:
            sid = r.get("img_path")
            if sid is None:
                continue

            is_hard = r.get("is_hard", False)
            if isinstance(is_hard, str):
                is_hard = is_hard.lower() == "true"
            if is_hard:
                continue

            corr_raw = r.get("correct_dim_buckets", [])
            if not corr_raw:
                continue
            # Normalize to floats
            corr = []
            for b in corr_raw:
                try:
                    corr.append(float(b))
                except Exception:
                    continue
            # Keep only those that exist in BUCKETS
            corr = [b for b in corr if b in BUCKETS]
            if not corr:
                continue

            # Multi-hot targets: 1 for each correct bucket, 0 otherwise
            targets = np.zeros(len(BUCKETS), dtype=np.float32)
            for b in corr:
                idx = BUCKETS.index(b)
                targets[idx] = 1.0

            opt_b = r.get("optimal_dim_bucket", None)
            try:
                opt_b = float(opt_b) if opt_b is not None else min(corr)
            except Exception:
                opt_b = min(corr)

            out[sid] = {
                "targets": targets,
                "correct_dim_buckets": corr,
                "optimal_dim_bucket": opt_b,
            }

    return out

# ---------------------------------------------------------------------
# Feature table for training
# ---------------------------------------------------------------------

def read_features_table_multi(features_paths: List[str]) -> Tuple[Dict[str, Dict[str, float]], List[str]]:
    """
    Reads all ds_XX/features.jsonl files and builds:
      - feat_table[id] -> {feature_name: value}
      - feat_names: sorted list of feature names
    """
    table: Dict[str, Dict[str, float]] = {}
    name_set = set()

    for p in features_paths:
        rows = load_jsonl(p)
        for r in rows:
            sid = r.get("image_id")
            if sid is None:
                continue
            feats = {}
            # META
            for k in META_FEATURES:
                feats[k] = float(r.get(k, 0.0))
                name_set.add(k)
            # extras
            for k, v in r.get("features", {}).items():
                feats[k] = float(v)
                name_set.add(k)
            table[sid] = feats

    feat_names = sorted(list(name_set))
    return table, feat_names

def tensorize_features(ids: List[str],
                       feat_table: Dict[str, Dict[str, float]],
                       feat_names: List[str]) -> Tuple[torch.Tensor, List[str]]:
    X: List[List[float]] = []
    keep: List[str] = []
    for i in ids:
        feats = feat_table.get(i)
        if feats is None:
            continue
        X.append([float(feats.get(k, 0.0)) for k in feat_names])
        keep.append(i)
    return torch.tensor(X, dtype=torch.float32), keep

def tensorize_targets(ids: List[str],
                      target_table: Dict[str, Dict[str, Any]]) -> Tuple[torch.Tensor, List[str]]:
    Y: List[List[float]] = []
    keep: List[str] = []
    for i in ids:
        t = target_table.get(i)
        if t is None:
            continue
        targets = t["targets"]
        Y.append(targets.tolist())
        keep.append(i)
    return torch.tensor(Y, dtype=torch.float32), keep

# ---------------------------------------------------------------------
# Model / training utilities
# ---------------------------------------------------------------------

class MLPSelector(nn.Module):
    def __init__(self, input_dim: int, num_scales: int, hidden_layers: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, num_scales))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def zscore_fit(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = X.mean(dim=0, keepdim=True)
    sigma = X.std(dim=0, keepdim=True).clamp_min(1e-8)
    return mu, sigma

def zscore_apply(X: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (X - mu) / sigma

def set_cross_entropy_loss(logits: torch.Tensor,
                           targets: torch.Tensor,
                           mask: torch.Tensor) -> torch.Tensor:
    """
    Set cross-entropy for multi-positive labels with single-choice decoding.

    - logits: [B, K]
    - targets: [B, K], multi-hot (>0 means "positive class" for that example)
    - mask: [B, K], 1 for available classes, 0 for unavailable

    For rows with at least one positive:
      loss_pos = -log P(predicted class ∈ positive_set)

    For rows with no positives:
      loss_neg = mean softplus(logits) over available classes
    """
    # Mask out unavailable classes
    logits = logits.masked_fill(mask <= 0, float("-inf"))

    pos_mask = (targets > 0) & (mask > 0)
    has_pos = pos_mask.any(dim=1)

    loss_pos = logits.new_tensor(0.0)
    if has_pos.any():
        logits_pos = logits[has_pos]
        pos_mask_pos = pos_mask[has_pos]
        lse_all = torch.logsumexp(logits_pos, dim=1)
        lse_pos = torch.logsumexp(
            logits_pos.masked_fill(~pos_mask_pos, float("-inf")),
            dim=1
        )
        loss_pos = -(lse_pos - lse_all).mean()

    loss_neg = logits.new_tensor(0.0)
    if (~has_pos).any():
        neg_logits = logits[~has_pos]
        loss_neg = F.softplus(neg_logits).mean()

    return loss_pos + loss_neg

@dataclass
class TrainConfig:
    mlp_layers: List[int] = field(default_factory=lambda: [256, 128])
    lr: float = 1e-3
    weight_decay: float = 2e-4
    batch_size: int = 128
    epochs: int = 25
    seed: int = 42
    device: str = "cuda"

def train_stage(pairs_file: str,
                out_dir: str,
                tcfg: TrainConfig,
                features_paths: List[str] | None = None) -> None:
    """
    Single-pass training:
      - Combine all datasets
      - No K-fold, no validation
      - Train on all examples using soft cross-entropy loss
    """
    pairs = read_pairs_file(pairs_file)
    collated_paths = [c for (c, _) in pairs]

    # If features_paths not provided, infer them from ds_XX directories
    if features_paths is None:
        # In the unified setup we expect a single combined features.jsonl
        feat_p = Path(out_dir) / "features.jsonl"
        if not feat_p.exists():
            raise RuntimeError(f"Expected features file not found: {feat_p}")
        features_paths = [str(feat_p)]

    if not features_paths:
        raise RuntimeError("No features.jsonl files found for training.")

    # Build targets
    target_table = build_targets_from(collated_paths)

    # Build feature table
    feat_table, feat_names = read_features_table_multi(features_paths)

    # Intersection of ids
    ids_all = sorted(set(feat_table.keys()) & set(target_table.keys()))
    if not ids_all:
        raise RuntimeError("No overlapping ids between features and collated data.")

    print(f"[Train] Total training samples: {len(ids_all)}")

    X, ids_used = tensorize_features(ids_all, feat_table, feat_names)
    Y, ids_used2 = tensorize_targets(ids_used, target_table)

    # Align ids if any were filtered
    if ids_used != ids_used2:
        # defensive; but in normal flow these should match
        common = sorted(set(ids_used) & set(ids_used2))
        X, _ = tensorize_features(common, feat_table, feat_names)
        Y, _ = tensorize_targets(common, target_table)

    # Normalize
    mu, sigma = zscore_fit(X)
    Xn = zscore_apply(X, mu, sigma)

    device = pick_device(tcfg.device)
    model = MLPSelector(
        input_dim=Xn.shape[1],
        num_scales=len(BUCKETS),
        hidden_layers=tcfg.mlp_layers,
    ).to(device)

    opt = optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    n = Xn.shape[0]
    bs = tcfg.batch_size

    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        idx = torch.randperm(n)
        X_shuffled = Xn[idx]
        Y_shuffled = Y[idx]
        total_loss = 0.0

        for start in range(0, n, bs):
            end = min(n, start + bs)
            xb = X_shuffled[start:end].to(device)
            yb = Y_shuffled[start:end].to(device)

            mb = torch.ones_like(yb, dtype=torch.float32, device=device)

            opt.zero_grad()
            logits = model(xb)
            loss = set_cross_entropy_loss(logits, yb, mb)
            loss.backward()
            opt.step()

            total_loss += float(loss.item()) * (end - start)

        avg_loss = total_loss / n
        print(f"[Train] Epoch {epoch}/{tcfg.epochs} - loss={avg_loss:.6f}")

    # Save model and scaler
    model_path = Path(out_dir) / "model.pt"
    scaler_path = Path(out_dir) / "scaler.npz"

    # Store everything needed for inference in model.pt so it can be
    # loaded from a different codebase/interface without depending on
    # this training script's internals.
    model_artifact: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "feature_names": feat_names,
        "buckets": BUCKETS,
        "mlp_layers": tcfg.mlp_layers,
        # z-score normalization parameters
        "scaler_mean": mu.cpu().numpy().astype(np.float32),
        "scaler_std": sigma.cpu().numpy().astype(np.float32),
    }
    torch.save(model_artifact, model_path)

    # Keep separate scaler.npz for backwards compatibility / non-PyTorch consumers.
    np.savez(
        scaler_path,
        mean=mu.cpu().numpy().astype(np.float32),
        std=sigma.cpu().numpy().astype(np.float32),
    )

# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Simple dynamic-resizer selector pipeline (new collated format)")
    ap.add_argument("--mode", choices=["extract", "train", "auto"], default="auto")
    ap.add_argument("--pairs_file", required=True,
                    help="Text file with alternating lines: collated.jsonl then images_root.")
    ap.add_argument("--out_dir", required=True)

    # Extraction knobs
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--uigraph_grid", default="14x14", help="Format HxW, e.g. 14x14")
    ap.add_argument("--uigraph_quantile", type=float, default=0.15)
    ap.add_argument("--uigraph_threshold", type=float, default=None)
    ap.add_argument("--processing_max_megapixels", type=float, default=6.0,
                    help="Cap internal compute resolution (0 to disable)")

    # Training knobs
    ap.add_argument("--mlp_layers", default="256,128")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)

    return ap.parse_args()

def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)

    # Parse grid
    try:
        gh, gw = map(int, args.uigraph_grid.lower().replace("x", " ").split())
    except Exception:
        gh, gw = 14, 14

    ecfg = ExtractConfig(
        device=args.device,
        uigraph_grid_h=gh,
        uigraph_grid_w=gw,
        uigraph_threshold=(None if args.uigraph_threshold is None else float(args.uigraph_threshold)),
        uigraph_quantile=float(args.uigraph_quantile),
        processing_max_megapixels=float(args.processing_max_megapixels),
    )

    mlp_layers = [int(x) for x in args.mlp_layers.split(",") if x.strip()]
    if not mlp_layers:
        mlp_layers = [256, 128]

    tcfg = TrainConfig(
        mlp_layers=mlp_layers,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        seed=int(args.seed),
        device=args.device,
    )

    features_paths: List[str] | None = None

    # Stage: extract
    if args.mode in ("extract", "auto"):
        print("\n=== STAGE 1: FEATURE EXTRACTION ===")
        features_paths = extract_stage(args.pairs_file, str(out_dir), ecfg)

    # Stage: train
    if args.mode in ("train", "auto"):
        print("\n=== STAGE 2: TRAIN (single pass, no validation) ===")
        train_stage(args.pairs_file, str(out_dir), tcfg, features_paths=features_paths)

if __name__ == "__main__":
    main()
