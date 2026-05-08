#!/usr/bin/env python3
# Feature-centric DINOv2 visualization over arbitrary-size GUI images (no resize/crop).
# Outputs: Patch-RGB, CLS-similarity, TokenCut-style 2-way mask, LOST-inspired mask.
#
# Usage (same arg API as before):
#   python dinov2_features_viz.py --input img.png --output ./outdir
#   python dinov2_features_viz.py -i img.png -o ./outdir --model facebook/dinov2-base --device cuda
#
# Dependencies:
#   pip install torch torchvision pillow transformers scikit-learn scipy matplotlib

import argparse
from pathlib import Path
from contextlib import nullcontext
import sys

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, Dinov2Model

from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
SUPER_PATCH_SIZE = 28  # user requested 28x28 squares
KNN_K = 10             # neighbors per node for sparse graphs
PPR_ALPHA = 0.15       # teleport prob for LOST-inspired PPR
PPR_STEPS = 50         # power-iteration steps
OVERLAY_ALPHA = 0.45   # for heatmaps & masks


# ----------------------------------------------------------------------
# Small utils
# ----------------------------------------------------------------------
def normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def to_pixel_values_no_resize(img: Image.Image, processor: AutoImageProcessor) -> torch.Tensor:
    # No resize/crop — feed raw dimensions
    t = processor(images=img, return_tensors="pt", do_resize=False, do_center_crop=False)
    return t["pixel_values"]  # [1,3,H,W]


def infer_grid_and_regs(pixel_values: torch.Tensor, model: Dinov2Model) -> tuple[int, int, int]:
    # Returns (num_register_tokens, gh, gw) for ViT patch grid
    num_reg = int(getattr(model.config, "num_register_tokens", 0))
    ps = int(getattr(model.config, "patch_size", 14))  # DINOv2 uses 14 for S/B/L/G
    H, W = pixel_values.shape[-2:]
    gh, gw = H // ps, W // ps  # remainder (bottom/right) is ignored by the patch embed conv
    return num_reg, gh, gw


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (np.maximum(n, eps))


def upsample_grid_to_image(grid: np.ndarray, img_size: tuple[int, int], method="nearest") -> Image.Image:
    # grid: (gh, gw) or (gh, gw, 3), values in [0,1]
    pil = Image.fromarray(np.clip(grid * 255.0, 0, 255).astype(np.uint8))
    if method == "nearest":
        pil = pil.resize(img_size, Image.NEAREST)
    else:
        pil = pil.resize(img_size, Image.BILINEAR)
    return pil


def overlay_heatmap(base: Image.Image, heat01_hw: np.ndarray, alpha: float = OVERLAY_ALPHA) -> Image.Image:
    import matplotlib
    heat = Image.fromarray((heat01_hw * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    heat_np = np.array(heat).astype(np.float32) / 255.0
    cmap = matplotlib.colormaps.get_cmap("jet")
    heat_rgb = (cmap(heat_np)[..., :3] * 255).astype(np.uint8)
    base_np = np.array(base).astype(np.uint8)
    out = (alpha * heat_rgb + (1 - alpha) * base_np).astype(np.uint8)
    return Image.fromarray(out)


def overlay_binary_mask(base: Image.Image, mask_hw: np.ndarray, alpha: float = OVERLAY_ALPHA, color=(255, 0, 0)) -> Image.Image:
    mask_img = Image.fromarray((mask_hw > 0).astype(np.uint8) * 255).resize(base.size, Image.NEAREST)
    mask_np = np.array(mask_img).astype(np.float32) / 255.0        # (H, W)
    mask_np = mask_np[..., None]                                   # (H, W, 1) for RGB broadcast
    base_np = np.array(base).astype(np.float32)                    # (H, W, 3)
    color_np = np.ones_like(base_np) * np.array(color, dtype=np.float32)
    out = (base_np * (1 - alpha * mask_np) + color_np * (alpha * mask_np)).astype(np.uint8)
    return Image.fromarray(out)


def save_outputs(outpath: Path, images: dict[str, Image.Image], maps: dict[str, np.ndarray]):
    # If outpath has a suffix (file), use stem as prefix; else use dir + 'dinov2'
    if outpath.suffix:
        outdir, prefix = outpath.parent, outpath.stem
    else:
        outdir, prefix = outpath, "dinov2"
    outdir.mkdir(parents=True, exist_ok=True)

    for key, im in images.items():
        if im is not None:
            im.save(outdir / f"{prefix}_{key}.png")
    for key, arr in maps.items():
        if arr is not None:
            np.save(outdir / f"{prefix}_{key}.npy", arr)


# ----------------------------------------------------------------------
# DINOv2 feature extraction (no attentions)
# ----------------------------------------------------------------------
@torch.inference_mode()
def extract_dinov2_features(
    img_pil: Image.Image,
    model_id_or_path: str,
    device: str = "cuda",
    dtype = torch.bfloat16,
):
    processor = AutoImageProcessor.from_pretrained(model_id_or_path)
    pixel_values = to_pixel_values_no_resize(img_pil, processor).to(device)

    model = Dinov2Model.from_pretrained(model_id_or_path, output_attentions=False).to(device).eval()

    # autocast for memory/speed (H200: bfloat16 is ideal)
    ctx = torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else nullcontext()
    with ctx:
        out = model(pixel_values=pixel_values)  # last_hidden_state: [1, 1+R+N, D]

    num_reg, gh, gw = infer_grid_and_regs(pixel_values, model)
    feats = out.last_hidden_state[0]               # [1+R+N, D]
    cls = feats[0]                                 # [D]
    patches = feats[1 + num_reg:]                  # [N, D] with N = gh*gw

    D = patches.shape[-1]
    patches = patches.reshape(gh, gw, D).detach().float().cpu().numpy()
    cls = cls.detach().float().cpu().numpy()

    ps = int(getattr(model.config, "patch_size", 14))
    return patches, cls, (gh, gw, ps)


# ----------------------------------------------------------------------
# Aggregate to 28x28 “super-patches”
#   - If SUPER_PATCH_SIZE is a multiple of model patch size, we pool k×k tokens.
#   - Else we fall back to k=1 (i.e., native ViT patch grid).
# ----------------------------------------------------------------------
def aggregate_to_superpatch(patches_hwd: np.ndarray, ps: int, super_ps: int = SUPER_PATCH_SIZE):
    gh, gw, D = patches_hwd.shape
    if super_ps % ps != 0:
        # Cannot form exact 28x28 squares from ViT patches; fallback to 1×1 (no pooling).
        k = 1
    else:
        k = super_ps // ps
    new_h = gh // k
    new_w = gw // k
    # center crop on the token grid so pooling is exact
    gh_eff, gw_eff = new_h * k, new_w * k
    patches_hwd = patches_hwd[:gh_eff, :gw_eff, :]

    # average pool k×k tokens → super-patch
    pooled = patches_hwd.reshape(new_h, k, new_w, k, D).mean(axis=(1, 3))
    return pooled  # shape: [Gh, Gw, D], where Gh=gh//k, Gw=gw//k, each maps to ~28x28 pixels


# ----------------------------------------------------------------------
# Feature-centric views
# ----------------------------------------------------------------------
def view_patch_rgb(super_feats_hwd: np.ndarray) -> np.ndarray:
    H, W, D = super_feats_hwd.shape
    X = super_feats_hwd.reshape(H * W, D)
    X = l2_normalize_rows(X)
    pca = PCA(n_components=3)
    rgb = pca.fit_transform(X)  # [HW, 3]
    rgb = normalize01(rgb)      # min-max per-channel jointly
    rgb = rgb.reshape(H, W, 3)
    return rgb  # in [0,1]


def view_cls_similarity(super_feats_hwd: np.ndarray, cls_vec: np.ndarray) -> np.ndarray:
    H, W, D = super_feats_hwd.shape
    X = l2_normalize_rows(super_feats_hwd.reshape(H * W, D))
    c = cls_vec / (np.linalg.norm(cls_vec) + 1e-6)
    sim = X @ c  # [HW]
    sim = normalize01(sim)
    return sim.reshape(H, W)


# ---- TokenCut-style 2-way normalized cut on sparse kNN graph ----
def build_sparse_affinity(X: np.ndarray, k: int = KNN_K) -> csr_matrix:
    """
    X: [N, D], L2-normalized.
    Returns symmetric sparse affinity W (cosine similarity, ReLU at 0).
    """
    N, D = X.shape
    # cosine distances in sklearn => distance = 1 - cosine_similarity
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, N), metric="cosine").fit(X)
    dist, ind = nbrs.kneighbors(X, return_distance=True)  # includes self at index 0

    rows, cols, vals = [], [], []
    for i in range(N):
        for j_idx, d in zip(ind[i], dist[i]):
            if j_idx == i:
                continue
            s = max(0.0, 1.0 - float(d))  # cosine similarity, clipped at 0
            if s <= 0:
                continue
            rows.append(i); cols.append(j_idx); vals.append(s)

    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    # symmetrize by taking max(W, W.T)
    W = W.maximum(W.transpose())
    return W


def tokencut_segment(super_feats_hwd: np.ndarray, k: int = KNN_K):
    H, W, D = super_feats_hwd.shape
    X = l2_normalize_rows(super_feats_hwd.reshape(H * W, D))

    W_sp = build_sparse_affinity(X, k=k)  # sparse affinity
    deg = np.array(W_sp.sum(axis=1)).flatten()
    eps = 1e-8
    Dm12 = diags(1.0 / np.sqrt(np.maximum(deg, eps)))
    # Normalized Laplacian L_sym = I - D^{-1/2} W D^{-1/2}
    Lsym = diags(np.ones(W_sp.shape[0])) - (Dm12 @ W_sp @ Dm12)

    # Two smallest eigenpairs; the trivial eigenvector corresponds to eigenvalue ~0
    # Use 'SM' for smallest magnitude
    try:
        vals, vecs = eigsh(Lsym, k=2, which='SM', tol=1e-3, maxiter=500)
        fiedler = vecs[:, 1]
    except Exception as e:
        # Fallback: simple k-means on features if eigensolver struggles
        from sklearn.cluster import KMeans
        y = KMeans(n_clusters=2, n_init=5, random_state=0).fit_predict(X)
        seg = y.reshape(H, W)
        return seg

    # Binary partition by sign (or median for stability)
    thr = np.median(fiedler)
    seg = (fiedler > thr).astype(np.uint8).reshape(H, W)
    return seg


# ---- LOST-inspired: seed from graph structure + Personalized PageRank ----
def lost_like_segment(super_feats_hwd: np.ndarray, k: int = KNN_K, alpha: float = PPR_ALPHA, steps: int = PPR_STEPS):
    H, W, D = super_feats_hwd.shape
    X = l2_normalize_rows(super_feats_hwd.reshape(H * W, D))
    N = X.shape[0]

    W_sp = build_sparse_affinity(X, k=k)
    deg = np.array(W_sp.sum(axis=1)).flatten()
    # Choose a "distinctive" token as seed (low degree → less like surroundings)
    seed = int(np.argmin(deg))
    e = np.zeros(N, dtype=np.float32); e[seed] = 1.0

    # Row-normalized transition matrix P
    deg_eps = np.maximum(deg, 1e-8)
    Dinv = diags(1.0 / deg_eps)
    P = Dinv @ W_sp  # random-walk

    # Personalized PageRank: p_{t+1} = alpha * e + (1-alpha) * P^T p_t
    p = e.copy()
    for _ in range(steps):
        p = alpha * e + (1 - alpha) * (P.transpose() @ p)
        p = np.asarray(p).reshape(-1)

    # Threshold top q% as object (choose q by simple heuristic tied to area)
    q = 0.3
    thr = np.quantile(p, 1 - q)
    seg = (p >= thr).astype(np.uint8).reshape(H, W)
    return seg


# ----------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="DINOv2 feature-centric visualizations (no resize/crop): Patch-RGB, CLS-sim, TokenCut, LOST-like.")
    parser.add_argument("-i", "--input", required=True, help="Path to input image.")
    parser.add_argument("-o", "--output", required=True, help="Output directory OR file path with prefix.")
    parser.add_argument("--model", default="facebook/dinov2-base", help="HF model id or local path (e.g., facebook/dinov2-base).")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device (default: cuda).")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.exists():
        print(f"[ERROR] Input not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    img = Image.open(in_path).convert("RGB")

    # 1) Extract DINOv2 patch features (no attentions)
    dtype = torch.bfloat16 if args.device == "cuda" else None
    patches_hwd, cls_vec, (gh, gw, ps) = extract_dinov2_features(img, args.model, device=args.device, dtype=dtype)
    print(f"[INFO] ViT patch size = {ps}, token grid = {gh} x {gw} (~{ps} px each)")

    # 2) Aggregate to 28x28 “super-patches” (k×k pooling over ViT tokens)
    super_feats = aggregate_to_superpatch(patches_hwd, ps, SUPER_PATCH_SIZE)  # [H', W', D]
    Gh, Gw, D = super_feats.shape
    print(f"[INFO] Super-patch grid = {Gh} x {Gw} (~{SUPER_PATCH_SIZE} px each)")

    # 3) Views
    images = {}
    maps = {}

    # 3a) Patch-RGB (PCA→RGB)
    rgb = view_patch_rgb(super_feats)  # [Gh, Gw, 3] in [0,1]
    rgb_img = upsample_grid_to_image(rgb, img.size, method="nearest")  # keep crisp blocks
    images["patchrgb"] = rgb_img
    maps["patchrgb"] = rgb  # save low-res map

    # 3b) CLS similarity heatmap
    sim_hw = view_cls_similarity(super_feats, cls_vec)
    images["cls_similarity_overlay"] = overlay_heatmap(img, sim_hw, alpha=OVERLAY_ALPHA)
    maps["cls_similarity"] = sim_hw

    # 3c) TokenCut-style 2-way segmentation
    try:
        seg_tc = tokencut_segment(super_feats, k=KNN_K)  # [Gh, Gw] {0,1}
    except Exception as e:
        print(f"[WARN] TokenCut eigensolver failed ({e}); falling back to KMeans.", file=sys.stderr)
        from sklearn.cluster import KMeans
        X = l2_normalize_rows(super_feats.reshape(Gh * Gw, D))
        y = KMeans(n_clusters=2, n_init=5, random_state=0).fit_predict(X)
        seg_tc = y.reshape(Gh, Gw).astype(np.uint8)

    images["tokencut_mask_overlay"] = overlay_binary_mask(img, seg_tc, alpha=OVERLAY_ALPHA, color=(255, 0, 0))
    maps["tokencut_mask"] = seg_tc

    # 3d) LOST-inspired seeded PPR segmentation
    seg_lost = lost_like_segment(super_feats, k=KNN_K, alpha=PPR_ALPHA, steps=PPR_STEPS)
    images["lost_mask_overlay"] = overlay_binary_mask(img, seg_lost, alpha=OVERLAY_ALPHA, color=(0, 255, 0))
    maps["lost_mask"] = seg_lost

    # 4) Save all
    save_outputs(out_path, images, maps)

    # Friendly summary
    if out_path.suffix:
        outdir, prefix = out_path.parent, out_path.stem
    else:
        outdir, prefix = out_path, "dinov2"
    print(f"[DONE] Saved under: {outdir.resolve()}")
    print(f"       Files start with: {prefix}_*")
    print("       Produced: patchrgb.png (and .npy), cls_similarity_overlay.png (+ .npy),")
    print("                 tokencut_mask_overlay.png (+ .npy), lost_mask_overlay.png (+ .npy)")


if __name__ == "__main__":
    main()
