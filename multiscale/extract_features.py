import argparse
import json
import os
import time
from glob import glob
from typing import Dict, Any, List

import numpy as np
from PIL import Image, ImageFile
from scipy import ndimage
from numpy.fft import rfft2
import math

ImageFile.LOAD_TRUNCATED_IMAGES = True

def to_np_gray(img: Image.Image):
    g = img.convert('L')
    return np.asarray(g, dtype=np.float32) / 255.0

def gradient_features(gray):
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    m = float(mag.mean())
    v = float(mag.var())
    # fraction of strong gradients at two thresholds
    t1, t2 = 0.08, 0.16
    f1 = float((mag > t1).mean())
    f2 = float((mag > t2).mean())
    # orientation histogram (weighted by magnitude), 8 bins
    ang = np.arctan2(gy, gx)  # [-pi, pi]
    bins = np.linspace(-np.pi, np.pi, 9)
    hist, _ = np.histogram(ang, bins=bins, weights=mag)
    hist = hist / (hist.sum() + 1e-6)
    hist = hist.astype(np.float32)
    return {
        "grad_mean": m,
        "grad_var": v,
        "edge_frac_t1": f1,
        "edge_frac_t2": f2,
        **{f"orient_bin_{i}": float(hist[i]) for i in range(8)}
    }

def frequency_features(gray):
    F = np.abs(rfft2(gray))
    # split low/high halves along the horizontal frequency axis
    mid = F.shape[1] // 2
    low = F[:, :mid].mean() + 1e-6
    high = F[:, mid:].mean() + 1e-6
    hf_ratio = float(high / low)
    # spectral entropy proxy
    P = F / (F.sum() + 1e-6)
    spec_ent = float(-np.sum(P * np.log(P + 1e-6)))
    return {"hf_ratio": hf_ratio, "spectral_entropy": spec_ent}

def entropy_contrast_features(gray):
    H = np.histogram((gray*255).astype(np.uint8), bins=256, range=(0,255))[0].astype(np.float32)
    H = H / (H.sum() + 1e-6)
    img_ent = float(-np.sum(H * np.log(H + 1e-6)))
    std = float(gray.std())
    dr = float(gray.max() - gray.min())
    return {"img_entropy": img_ent, "img_std": std, "dyn_range": dr}


class UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.int8)
    def find(self, x: int) -> int:
        # Path compression
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Union by rank
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1

def _patchify(gray: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """Return (gh, gw, ph, pw) patches covering the full image via uniform grid."""
    H, W = gray.shape
    ph = H // gh
    pw = W // gw
    # Crop to exact multiple to avoid ragged patches
    Hc = ph * gh
    Wc = pw * gw
    if Hc <= 0 or Wc <= 0:
        raise ValueError(f"Image too small for grid {gh}x{gw}.")
    g = gray[:Hc, :Wc]
    patches = (g.reshape(gh, ph, gw, pw)
                .swapaxes(1,2))  # (gh, gw, ph, pw)
    return patches

def _patch_descriptors(patches: np.ndarray) -> np.ndarray:
    """Compute compact per-patch descriptors for similarity decisions.
    Input: (gh, gw, ph, pw) grayscale patches.
    Output: (gh, gw, d) where d = 4 (mean, std, grad_mean, grad_std)."""
    gh, gw, ph, pw = patches.shape
    # Mean/Std
    mean = patches.mean(axis=(2,3))
    std = patches.std(axis=(2,3))
    # Gradients inside patches (Sobel)
    # Compute on full image-like stack for efficiency
    gx = ndimage.sobel(patches, axis=2)  # along patch height
    gy = ndimage.sobel(patches, axis=3)  # along patch width
    mag = np.hypot(gx, gy)
    gmean = mag.mean(axis=(2,3))
    gstd = mag.std(axis=(2,3))
    desc = np.stack([mean, std, gmean, gstd], axis=-1)  # (gh, gw, 4)
    return desc.astype(np.float32)

def build_uigraph(gray: np.ndarray,
                  grid_h: int = 14,
                  grid_w: int = 14,
                  threshold: float = None,
                  quantile: float = 0.15) -> Dict[str, Any]:
    """
    Construct a UIGraph by merging adjacent patches whose descriptor distance <= threshold.
    If threshold is None, we set it to the specified quantile of all neighbor distances (auto).
    Returns a dict with labels, and several graph-derived features.
    """
    patches = _patchify(gray, grid_h, grid_w)         # (gh, gw, ph, pw)
    desc = _patch_descriptors(patches)                # (gh, gw, d)
    gh, gw, d = desc.shape
    to_lin = lambda i, j: i * gw + j
    uf = UnionFind(gh * gw)

    # Compute all neighbor diffs once
    diffs = []
    # Right neighbors
    for i in range(gh):
        for j in range(gw - 1):
            a = desc[i, j]; b = desc[i, j+1]
            diffs.append(float(np.linalg.norm(a - b)))
    # Bottom neighbors
    for i in range(gh - 1):
        for j in range(gw):
            a = desc[i, j]; b = desc[i+1, j]
            diffs.append(float(np.linalg.norm(a - b)))
    diffs = np.array(diffs, dtype=np.float32)
    total_edges = diffs.size
    if total_edges == 0:
        # degenerate case
        labels = np.arange(gh*gw, dtype=np.int32).reshape(gh, gw)
        return {
            "labels": labels,
            "num_components": gh*gw,
            "largest_comp_size": 1,
            "largest_comp_frac": 1.0/(gh*gw),
            "comp_sizes": [1]*(gh*gw),
            "edge_cuts": 0,
            "edge_cut_frac": 0.0,
            "merged_edges": 0,
            "merge_frac": 0.0,
            "label_entropy": 0.0
        }

    # Auto threshold if not provided
    thr = threshold if threshold is not None else float(np.quantile(diffs, quantile))

    merged = 0
    # Union by right neighbors
    for i in range(gh):
        for j in range(gw - 1):
            a_idx = to_lin(i, j); b_idx = to_lin(i, j+1)
            dist = float(np.linalg.norm(desc[i, j] - desc[i, j+1]))
            if dist <= thr:
                if uf.find(a_idx) != uf.find(b_idx):
                    uf.union(a_idx, b_idx)
                    merged += 1
    # Union by bottom neighbors
    for i in range(gh - 1):
        for j in range(gw):
            a_idx = to_lin(i, j); b_idx = to_lin(i+1, j)
            dist = float(np.linalg.norm(desc[i, j] - desc[i+1, j]))
            if dist <= thr:
                if uf.find(a_idx) != uf.find(b_idx):
                    uf.union(a_idx, b_idx)
                    merged += 1

    # Relabel components to [0..C-1]
    roots = np.array([uf.find(x) for x in range(gh*gw)], dtype=np.int32)
    # Map unique roots to compact labels
    uniq, inv = np.unique(roots, return_inverse=True)
    labels = inv.reshape(gh, gw)
    # Component sizes
    counts = np.bincount(inv, minlength=uniq.size)
    comp_sizes = counts.tolist()
    num_components = int(uniq.size)
    largest = int(counts.max()) if counts.size > 0 else 0
    largest_frac = float(largest) / float(gh*gw)

    # Edge cuts: neighbors with different labels
    cuts = 0
    # Right neighbors
    for i in range(gh):
        for j in range(gw - 1):
            if labels[i, j] != labels[i, j+1]:
                cuts += 1
    # Bottom neighbors
    for i in range(gh - 1):
        for j in range(gw):
            if labels[i, j] != labels[i+1, j]:
                cuts += 1
    edge_cuts = cuts
    edge_cut_frac = float(edge_cuts) / float(total_edges)
    merge_frac = float(merged) / float(total_edges)

    # Label entropy (size-weighted distribution over components)
    p = counts / (counts.sum() + 1e-8)
    label_entropy = float(-(p * np.log(p + 1e-12)).sum())

    return {
        "labels": labels,
        "num_components": num_components,
        "largest_comp_size": largest,
        "largest_comp_frac": largest_frac,
        "comp_sizes": comp_sizes,
        "edge_cuts": edge_cuts,
        "edge_cut_frac": edge_cut_frac,
        "merged_edges": merged,
        "merge_frac": merge_frac,
        "label_entropy": label_entropy
    }

def uigraph_features(gray: np.ndarray,
                     grid_h: int = 14,
                     grid_w: int = 14,
                     threshold: float = None,
                     quantile: float = 0.15) -> Dict[str, float]:
    G = build_uigraph(gray, grid_h=grid_h, grid_w=grid_w, threshold=threshold, quantile=quantile)
    sizes = np.array(G["comp_sizes"], dtype=np.float32) if len(G["comp_sizes"]) else np.array([0.0], dtype=np.float32)
    # Quantiles on component sizes
    q10 = float(np.quantile(sizes, 0.10)) if sizes.size > 0 else 0.0
    q50 = float(np.quantile(sizes, 0.50)) if sizes.size > 0 else 0.0
    q90 = float(np.quantile(sizes, 0.90)) if sizes.size > 0 else 0.0
    singleton_frac = float((sizes == 1).mean()) if sizes.size > 0 else 0.0
    return {
        "uig_num_components": float(G["num_components"]),
        "uig_largest_comp_size_patches": float(G["largest_comp_size"]),
        "uig_largest_comp_frac": float(G["largest_comp_frac"]),
        "uig_comp_size_mean": float(sizes.mean() if sizes.size > 0 else 0.0),
        "uig_comp_size_median": float(np.median(sizes) if sizes.size > 0 else 0.0),
        "uig_comp_size_std": float(sizes.std() if sizes.size > 1 else 0.0),
        "uig_comp_size_p10": q10,
        "uig_comp_size_p50": q50,
        "uig_comp_size_p90": q90,
        "uig_singleton_frac": singleton_frac,
        "uig_total_edges": float((G["edge_cuts"] + G["merged_edges"])),
        "uig_merged_edges": float(G["merged_edges"]),
        "uig_merge_frac": float(G["merge_frac"]),
        "uig_edge_cuts": float(G["edge_cuts"]),
        "uig_edge_cut_frac": float(G["edge_cut_frac"]),
        "uig_label_entropy": float(G["label_entropy"]),
    }


def compute_features(img: Image.Image,
                     uigraph_grid_h: int = 14,
                     uigraph_grid_w: int = 14,
                     uigraph_threshold: float = None,
                     uigraph_quantile: float = 0.15) -> Dict[str, float]:
    gray = to_np_gray(img)
    feats = {}
    feats.update(gradient_features(gray))
    feats.update(frequency_features(gray))
    feats.update(entropy_contrast_features(gray))

    feats.update(uigraph_features(
        gray,
        grid_h=uigraph_grid_h,
        grid_w=uigraph_grid_w,
        threshold=uigraph_threshold,
        quantile=uigraph_quantile
    ))

    return feats

def collect_images(root: str, exts=(".png",)):
    paths = []
    for ext in exts:
        paths.extend(glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    return sorted(paths)

def rel_image_id(root: str, path: str) -> str:
    rid = os.path.relpath(path, root).replace("\\", "/")
    return rid

IMAGE_FACTOR: int = 14
MIN_PIXELS: int = 448 * 448
MAX_PIXELS: int = 1820 * 1820
MAX_RATIO: float = 64.0

def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor

def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    """
    Rescales the image so that:
      1) Both dimensions are divisible by 'factor'.
      2) Total pixels within ['min_pixels', 'max_pixels'].
      3) Aspect ratio is maintained as closely as possible.
    Raises if absolute aspect ratio exceeds MAX_RATIO.
    Returns: (new_height, new_width)
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, ceil_by_factor(height * beta, factor))
        w_bar = max(factor, ceil_by_factor(width * beta, factor))
    return int(h_bar), int(w_bar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True, help="Root directory containing images (searched recursively for *.png).")
    ap.add_argument("--output_jsonl", required=True, help="Path to write the per-image features JSONL.")
    # UIGraph knobs
    ap.add_argument("--uigraph_grid_h", type=int, default=14, help="UIGraph grid height (#patches).")
    ap.add_argument("--uigraph_grid_w", type=int, default=14, help="UIGraph grid width (#patches).")
    ap.add_argument("--uigraph_threshold", type=float, default=None, help="Fixed adjacency threshold (L2 in patch descriptor); if None, use quantile.")
    ap.add_argument("--uigraph_quantile", type=float, default=0.15, help="Quantile for auto-threshold over neighbor diffs.")
    # Smart-resize knobs
    ap.add_argument("--sr_factor", type=int, default=14, help="Dimensions will be multiples of this factor.")
    ap.add_argument("--sr_min_pixels", type=int, default=448*448, help="Minimum total pixels after resize.")
    ap.add_argument("--sr_max_pixels", type=int, default=1820*1820, help="Maximum total pixels after resize.")
    ap.add_argument("--sr_max_ratio", type=float, default=64.0, help="Max allowed absolute aspect ratio (long/short).")

    args = ap.parse_args()

    img_paths = collect_images(args.images_root, exts=(".png",))
    if not img_paths:
        print("No images found.")
        return

    global MAX_RATIO
    MAX_RATIO = float(args.sr_max_ratio)

    with open(args.output_jsonl, "w", encoding="utf-8") as out:
        for p in img_paths:
            try:
                with Image.open(p) as im:
                    orig_w, orig_h = im.size
                    orig_mpx = (orig_w * orig_h) / 1e6
                    orig_ar = orig_w / orig_h if orig_h else 0.0
                    # Smart-resize BEFORE features using provided algorithm
                    sr_h, sr_w = smart_resize(
                        orig_h, orig_w,
                        factor=args.sr_factor,
                        min_pixels=args.sr_min_pixels,
                        max_pixels=args.sr_max_pixels
                    )
                    im_sr = im.resize((sr_w, sr_h), resample=Image.BICUBIC)
                    sr_mpx = (sr_w * sr_h) / 1e6
                    sr_ar = sr_w / sr_h if sr_h else 0.0
                    t0 = time.time()
                    feats = compute_features(
                        im_sr,
                        uigraph_grid_h=args.uigraph_grid_h,
                        uigraph_grid_w=args.uigraph_grid_w,
                        uigraph_threshold=args.uigraph_threshold,
                        uigraph_quantile=args.uigraph_quantile
                    )

                    latency_ms = (time.time() - t0) * 1000.0

                    record = {
                        "image_id": rel_image_id(args.images_root, p),
                        # original image meta
                        "width": int(orig_w),
                        "height": int(orig_h),
                        "megapixels": float(orig_mpx),
                        "aspect_ratio": float(orig_ar),
                        # smart-resized meta (used in features)
                        "sr_width": int(sr_w),
                        "sr_height": int(sr_h),
                        "sr_megapixels": float(sr_mpx),
                        "sr_aspect_ratio": float(sr_ar),
                        "preprocess_latency_ms": float(latency_ms),
                        "features": feats,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"Failed to process {p}: {e}")

if __name__ == "__main__":
    main()
