#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.nn.functional as F

ImageFile.LOAD_TRUNCATED_IMAGES = True

logging.basicConfig()
logger = logging.getLogger("pipeline_lookup_simple_auto_features")
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------
# Basic utils
# ---------------------------------------------------------------------


def ensure_dir(p: str | Path) -> str:
    p = str(p)
    os.makedirs(p, exist_ok=True)
    return p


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


def _floatish(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _boolish(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        lx = x.strip().lower()
        if lx in {"true", "1", "yes"}:
            return True
        if lx in {"false", "0", "no"}:
            return False
    return None


def _from_precomp_latency(rec: Dict[str, Any]) -> float:
    return float(rec.get("model_latency_s", rec.get("latency_s", 0.0)) or 0.0)


def _from_precomp_success(rec: Dict[str, Any]) -> bool:
    val = rec.get("success")
    if val is None:
        val = rec.get("pred_result")
    b = _boolish(val)
    return bool(b) if b is not None else False


def _from_precomp_bucket(rec: Dict[str, Any], key: str) -> Optional[float]:
    v = rec.get(key)
    return _floatish(v)


def _canonical_key(image_id: str, instruction: str) -> Tuple[str, str]:
    return (str(image_id), str(instruction).strip())


# ---------------------------------------------------------------------
# Precomputed index (same semantics as original)
# ---------------------------------------------------------------------


class PrecomputedIndex:
    """
    Index over precomputed VLM outputs per (image_id, instruction, bucket).
    """

    def __init__(self, path: str):
        from collections import defaultdict

        self.by_key_bucket: Dict[Tuple[str, str], Dict[float, Dict[str, Any]]] = defaultdict(dict)
        self.baseline: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._load(path)

    def _load(self, path: str):
        n = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                iid = str(rec.get("image_id"))
                ins = str(rec.get("instruction", ""))
                key = _canonical_key(iid, ins)

                rb = _from_precomp_bucket(rec, "resized_mpx_bucket")
                if rb is not None:
                    self.by_key_bucket[key][float(rb)] = rec

                is_baseline = False
                wr = rec.get("was_resized")
                if _boolish(wr) is False:
                    is_baseline = True
                else:
                    ob = _from_precomp_bucket(rec, "original_mpx_bucket")
                    if ob is not None and rb is not None and float(ob) == float(rb):
                        is_baseline = True
                if is_baseline and key not in self.baseline:
                    self.baseline[key] = rec
                n += 1
        logger.info(f"Loaded {n} precomputed lines from {path}.")

    def get_for_bucket(self, image_id: str, instruction: str, target_bucket: float) -> Optional[Dict[str, Any]]:
        key = _canonical_key(image_id, instruction)
        bucket_map = self.by_key_bucket.get(key)
        if not bucket_map:
            return None
        # exact
        if target_bucket in bucket_map:
            return bucket_map[target_bucket]
        # nearest fallback
        buckets = sorted(bucket_map.keys())
        if not buckets:
            return None
        nearest = min(buckets, key=lambda b: abs(b - target_bucket))
        if abs(nearest - target_bucket) > 1e-3:
            logger.warning(
                f"No exact precompute for bucket={target_bucket} on {image_id}; using nearest={nearest}."
            )
        return bucket_map[nearest]

    def get_baseline(self, image_id: str, instruction: str) -> Optional[Dict[str, Any]]:
        return self.baseline.get(_canonical_key(image_id, instruction))


# ---------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------


@dataclass
class SampleRow:
    image_id: str
    instruction: str
    orig_w: int
    orig_h: int


def _build_rows_from_precomp(pre: PrecomputedIndex) -> List[SampleRow]:
    rows: List[SampleRow] = []
    for (iid, ins), bucket_map in pre.by_key_bucket.items():
        base_rec = pre.get_baseline(iid, ins)
        if base_rec is None:
            base_rec = next(iter(bucket_map.values()))
        orig_size = base_rec.get("original_image_size", [0, 0])
        if not isinstance(orig_size, (list, tuple)) or len(orig_size) != 2:
            orig_size = [0, 0]
        rows.append(
            SampleRow(
                image_id=str(iid),
                instruction=str(ins),
                orig_w=int(orig_size[0]),
                orig_h=int(orig_size[1]),
            )
        )
    return rows


# ---------------------------------------------------------------------
# Simple selector model (same as in training script)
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


def zscore_apply(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (x - mu) / sigma.clamp_min(1e-8)


def load_simple_selector_checkpoint(
    model_pt: str, device: torch.device
) -> Tuple[MLPSelector, List[str], List[float], torch.Tensor, torch.Tensor]:
    """
    Expects:
      - model_state_dict
      - feature_names
      - buckets
      - mlp_layers
      - scaler_mean
      - scaler_std
    """
    blob = torch.load(model_pt, map_location="cpu", weights_only=False)
    state = blob["model_state_dict"]
    feat_names: List[str] = list(blob["feature_names"])
    buckets: List[float] = [float(b) for b in blob["buckets"]]
    mlp_layers: List[int] = [int(x) for x in blob.get("mlp_layers", [256, 128])]

    scaler_mean = torch.from_numpy(np.asarray(blob["scaler_mean"], dtype=np.float32)).to(device)
    scaler_std = torch.from_numpy(np.asarray(blob["scaler_std"], dtype=np.float32)).to(device)

    input_dim = len(feat_names)
    model = MLPSelector(
        input_dim=input_dim,
        num_scales=len(buckets),
        hidden_layers=mlp_layers,
    ).to(device)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(f"Selector missing keys={missing}, unexpected={unexpected}")
    model.eval()

    logger.info(
        f"Loaded simple selector from {model_pt}: input_dim={input_dim}, "
        f"num_scales={len(buckets)}, layers={mlp_layers}"
    )
    return model, feat_names, buckets, scaler_mean, scaler_std


# ---------------------------------------------------------------------
# Feature extraction pieces (ported from your simple pipeline)
# ---------------------------------------------------------------------

META_FEATURES = ["width", "height", "megapixels", "aspect_ratio"]


def timer_ms() -> float:
    return time.perf_counter() * 1000.0


def pick_device(user: str | None = None) -> torch.device:
    if user:
        return torch.device(user)
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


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


def sobel_mag(t: torch.Tensor) -> torch.Tensor:
    """Compute Sobel magnitude for 1x1xHxW tensor on the current device."""
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=torch.float32, device=t.device).view(1, 1, 3, 3)
    ky = torch.tensor([[1, 2, 1],
                       [0, 0, 0],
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


UIG_FEATURES = [
    "uig_num_components", "uig_largest_comp_size_patches", "uig_largest_comp_frac",
    "uig_comp_size_mean", "uig_comp_size_median", "uig_comp_size_std",
    "uig_comp_size_p10", "uig_comp_size_p50", "uig_comp_size_p90",
    "uig_singleton_frac", "uig_total_edges", "uig_merged_edges", "uig_merge_frac",
    "uig_edge_cuts", "uig_edge_cut_frac", "uig_label_entropy",
]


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


@dataclass
class ExtractConfig:
    device: str = "cuda"
    uigraph_grid_h: int = 14
    uigraph_grid_w: int = 14
    uigraph_threshold: float | None = None
    uigraph_quantile: float = 0.15
    processing_max_megapixels: float = 6.0  # for internal compute only


def extract_features_for_image(
    img: Image.Image, meta_w: int, meta_h: int, cfg: ExtractConfig
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Returns (features, group_latency_ms).
    Features include META + GRAD + FREQ + ENTROPY + UIG.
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
# Feature table load + on-the-fly extraction
# ---------------------------------------------------------------------


def load_feature_table(features_jsonl: str) -> Dict[str, Dict[str, float]]:
    table: Dict[str, Dict[str, float]] = {}
    n = 0
    with open(features_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            iid = str(rec.get("image_id", ""))
            if not iid:
                continue

            feats: Dict[str, float] = {}

            # META
            for k in ("width", "height", "megapixels", "aspect_ratio"):
                if k in rec:
                    try:
                        feats[k] = float(rec[k])
                    except Exception:
                        feats[k] = 0.0

            extra = rec.get("features", {}) or {}
            for k, v in extra.items():
                try:
                    feats[str(k)] = float(v)
                except Exception:
                    feats[str(k)] = 0.0

            table[iid] = feats
            n += 1
    logger.info(f"Loaded {n} feature rows from {features_jsonl}")
    return table


def extract_features_for_rows_if_needed(
    rows: List[SampleRow],
    image_root: Optional[str],
    features_jsonl: Optional[str],
    run_dir: str,
    extract_cfg: ExtractConfig,
) -> Dict[str, Dict[str, float]]:
    """
    If features_jsonl is provided, just load it.
    Otherwise, compute features for unique image_ids under image_root and
    save to run_dir/benchmark_features.jsonl.
    Returns image_id -> {feature_name: value}.
    """
    if features_jsonl is not None:
        return load_feature_table(features_jsonl)

    if image_root is None:
        raise ValueError("--image_root is required when --features_jsonl is not provided.")

    image_root_path = Path(image_root)
    out_path = Path(run_dir) / "benchmark_features.jsonl"
    logger.info(f"No features_jsonl provided; computing features to {out_path}")

    feat_table: Dict[str, Dict[str, float]] = {}
    done_ids: set[str] = set()

    with open(out_path, "w", encoding="utf-8") as fout:
        for r in rows:
            iid = r.image_id
            if iid in done_ids:
                continue

            img_path = image_root_path / iid
            if not img_path.is_file():
                logger.warning(f"Could not find image for image_id={iid} at {img_path}; skipping.")
                done_ids.add(iid)
                continue

            try:
                with Image.open(img_path) as im:
                    w0, h0 = im.size
                    feats, group_times = extract_features_for_image(im, w0, h0, extract_cfg)
                    total_ms = sum(group_times.get(k, 0.0)
                                   for k in ["meta", "grad", "freq", "entropy", "uig"]) \
                               + group_times.get("prep_overhead", 0.0)

                    # Build record for JSONL
                    rec = {
                        "image_id": iid,
                        **{k: feats[k] for k in META_FEATURES},
                        "features": {k: v for k, v in feats.items() if k not in META_FEATURES},
                        "latency_ms": group_times | {"total": float(total_ms)},
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    # Store flat feature mapping for inference
                    flat_feats = {k: rec[k] for k in META_FEATURES}
                    flat_feats.update(rec["features"])
                    feat_table[iid] = {str(k): float(v) for k, v in flat_feats.items()}
                    done_ids.add(iid)
            except Exception as e:
                logger.warning(f"Failed to process image for image_id={iid}: {e}")
                done_ids.add(iid)

    logger.info(f"Computed features for {len(feat_table)} images.")
    return feat_table


# ---------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Lookup pipeline using simple MLP selector, with optional on-the-fly feature extraction."
    )
    p.add_argument(
        "--precomputed_jsonl",
        type=str,
        required=True,
        help="JSONL containing per-(image,instruction,bucket) VLM outputs across all buckets.",
    )
    p.add_argument(
        "--selector_pt",
        type=str,
        required=True,
        help="Path to model.pt saved by the simple selector training script.",
    )
    p.add_argument("--test_name", type=str, required=True)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)

    # Features source:
    #  - If given, use this existing file.
    #  - Otherwise, compute features from images under --image_root.
    p.add_argument(
        "--features_jsonl",
        type=str,
        default=None,
        help="Optional existing features.jsonl. If omitted, features are computed and saved as benchmark_features.jsonl.",
    )
    p.add_argument(
        "--image_root",
        type=str,
        default=None,
        help="Root directory to resolve image paths as image_root / image_id when computing features.",
    )

    # Devices
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help='PyTorch device for selector inference (e.g. "cuda", "cuda:0", "cpu"). '
             "Default: cuda if available else cpu.",
    )
    p.add_argument(
        "--extract_device",
        type=str,
        default=None,
        help='Device for feature extraction (same format as --device). '
             "Default: same as --device if not given.",
    )

    # Extraction knobs (match your training script)
    p.add_argument("--uigraph_grid", default="14x14", help="Format HxW, e.g. 14x14")
    p.add_argument("--uigraph_quantile", type=float, default=0.15)
    p.add_argument("--uigraph_threshold", type=float, default=None)
    p.add_argument("--processing_max_megapixels", type=float, default=6.0,
                    help="Cap internal compute resolution (0 to disable)")

    return p


def main() -> None:
    args = build_argparser().parse_args()

    # Selector device
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using selector device: {device}")

    # Extract device
    extract_device_str = args.extract_device if args.extract_device is not None else str(device)
    logger.info(f"Using feature-extraction device: {extract_device_str}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Output dirs
    out_root = ensure_dir(args.output_dir) if args.output_dir else ensure_dir(os.path.join("runs", "infer_simple_auto"))
    run_dir = ensure_dir(os.path.join(out_root, f"run_{args.test_name}"))
    per_item_path = os.path.join(run_dir, f"results_{args.test_name}.jsonl")
    summary_path = os.path.join(run_dir, f"summary_{args.test_name}.json")

    # Load precomputed VLM results
    precomp = PrecomputedIndex(args.precomputed_jsonl)
    rows = _build_rows_from_precomp(precomp)
    if not rows:
        logger.warning("No valid samples to process (from precomputed_jsonl).")
        return
    logger.info(f"Loaded {len(rows)} items from precomputed_jsonl.")

    # Extraction config
    try:
        gh, gw = map(int, args.uigraph_grid.lower().replace("x", " ").split())
    except Exception:
        gh, gw = 14, 14
    extract_cfg = ExtractConfig(
        device=extract_device_str,
        uigraph_grid_h=gh,
        uigraph_grid_w=gw,
        uigraph_threshold=(None if args.uigraph_threshold is None else float(args.uigraph_threshold)),
        uigraph_quantile=float(args.uigraph_quantile),
        processing_max_megapixels=float(args.processing_max_megapixels),
    )

    # Features (load or compute)
    feat_table = extract_features_for_rows_if_needed(
        rows=rows,
        image_root=args.image_root,
        features_jsonl=args.features_jsonl,
        run_dir=run_dir,
        extract_cfg=extract_cfg,
    )

    # Load selector
    model, feat_names, bucket_vals, scaler_mean, scaler_std = load_simple_selector_checkpoint(
        args.selector_pt, device=device
    )
    num_buckets = len(bucket_vals)

    # Metrics accumulators
    per_item_lat_feat: List[float] = []      # feature vector assembly + normalization
    per_item_lat_sel: List[float] = []       # selector forward
    per_item_lat_model: List[float] = []     # VLM latency looked up
    per_item_lat_e2e: List[float] = []       # feature + selector + VLM
    successes = 0

    # Baseline accumulators
    per_item_lat_baseline_model: List[float] = []
    model_deltas_vs_baseline: List[float] = []  # (chosen - baseline)
    e2e_deltas_vs_baseline: List[float] = []    # (feat+sel+chosen) - (baseline only)
    successes_base = 0

    n_used = 0
    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in rows:
            feats = feat_table.get(r.image_id)
            if feats is None:
                logger.warning(f"Missing features for image_id={r.image_id}; skipping.")
                continue

            # 1) Feature vector assembly + normalization
            t0 = time.perf_counter()
            x_vec = [float(feats.get(name, 0.0)) for name in feat_names]
            x = torch.tensor([x_vec], dtype=torch.float32, device=device)  # [1, D]
            x_norm = zscore_apply(x, scaler_mean, scaler_std)
            t_feat = time.perf_counter() - t0
            per_item_lat_feat.append(t_feat)

            # 2) Selector forward
            t1 = time.perf_counter()
            with torch.no_grad():
                logits = model(x_norm)  # [1, K]
                idx = int(torch.argmax(logits, dim=-1)[0].item())
                probs = torch.softmax(logits.float(), dim=-1)[0].tolist()
            t_sel = time.perf_counter() - t1
            per_item_lat_sel.append(t_sel)

            # Guard index
            if idx < 0 or idx >= num_buckets:
                logger.warning(f"Predicted index {idx} out of range; clipping.")
                idx = max(0, min(idx, num_buckets - 1))
            chosen_bucket = float(bucket_vals[idx])

            # 3) Lookup chosen record and baseline
            chosen_rec = precomp.get_for_bucket(r.image_id, r.instruction, chosen_bucket)
            if chosen_rec is None:
                logger.warning(
                    f"Missing precomputed record for image={r.image_id}, bucket={chosen_bucket}. Skipping."
                )
                continue
            base_rec = precomp.get_baseline(r.image_id, r.instruction) or chosen_rec

            # 4) Extract metrics
            model_secs = _from_precomp_latency(chosen_rec)
            success = _from_precomp_success(chosen_rec)
            baseline_model_secs = _from_precomp_latency(base_rec)
            baseline_success = _from_precomp_success(base_rec)

            e2e_secs = t_feat + t_sel + model_secs

            per_item_lat_model.append(model_secs)
            per_item_lat_e2e.append(e2e_secs)
            per_item_lat_baseline_model.append(baseline_model_secs)
            successes += int(success)
            successes_base += int(baseline_success)

            # Deltas vs baseline
            model_delta = model_secs - baseline_model_secs
            e2e_delta = e2e_secs - baseline_model_secs  # baseline has no selector/feature cost
            model_deltas_vs_baseline.append(model_delta)
            e2e_deltas_vs_baseline.append(e2e_delta)

            rec_out = {
                "image_id": r.image_id,
                "instruction": r.instruction,
                "original_image_size": chosen_rec.get(
                    "original_image_size", [r.orig_w, r.orig_h]
                ),
                "selector_feature_latency_s": t_feat,
                "selector_inference_latency_s": t_sel,
                "model_latency_s": model_secs,
                "end_to_end_latency_s": e2e_secs,
                "selected_bucket_mpx": chosen_bucket,
                "selected_index": idx,
                "selector_probs": probs,
                "was_resized": bool(_boolish(chosen_rec.get("was_resized")) is True),
                "success": success,
                "baseline_model_latency_s": baseline_model_secs,
                "baseline_end_to_end_latency_s": baseline_model_secs,
                "baseline_success": baseline_success,
                "model_latency_delta_vs_baseline_s": model_delta,
                "end_to_end_latency_delta_vs_baseline_s": e2e_delta,
                "accuracy_delta_vs_baseline": int(success) - int(baseline_success),
                "pred_point_model_pixels": chosen_rec.get("pred_point_model_pixels"),
                "raw_model_output": chosen_rec.get("raw_model_output", ""),
                "selector_feature_type": "simple_mlp_handcrafted_features",
            }
            out_f.write(json.dumps(rec_out) + "\n")
            n_used += 1

    if n_used == 0:
        logger.warning("No items were successfully processed; not writing summary.")
        return

    acc = successes / max(1, n_used)
    base_acc = successes_base / max(1, n_used)
    summary = {
        "n_items": n_used,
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
        "arch_kind": "simple_mlp",
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Wrote per-item results to: {per_item_path}")
    logger.info(f"Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
