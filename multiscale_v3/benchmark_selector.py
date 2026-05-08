"""
benchmark_selector.py

Benchmark a GUI-VLM using a learned resolution selector (MLP) trained by train_selector.py.

Pipeline per item:
  1) Baseline: run VLM at ORIGINAL resolution once (or reuse a prior baseline JSONL via --unmodified_run_dir).
  2) Selector: compute features (same as extract_features.py), run MLP ensemble to choose a resize bucket,
     resize ONCE to that bucket, and run VLM once.

Logs per-item latencies:
  - selector_feature_latency_s
  - selector_inference_latency_s
  - model_latency_s
  - end_to_end_latency_s (sum of the above)

Also logs success (point-in-gt-box), raw model output, model-space coords, and chosen bucket.

Outputs:
  - selector_results_<test_name>.jsonl  (per item)
  - selector_summary_<test_name>.json   (aggregates + deltas vs baseline)

Requirements:
  - extract_features.py (must be importable)
  - A selector run dir with fold_*/ckpt_best.pt and scaler.(json|npz) as produced by train_selector.py.
"""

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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
import psutil
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_FACTOR: int = 14
MIN_PIXELS: int = 448 * 448
MAX_PIXELS: int = 1820 * 1820
MAX_RATIO: float = 64.0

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


# ---- Utilities from your multi_res_benchmark_ss.py (adapters, coord parsing, resize helper) ----

def _is_oom_error(e: Exception) -> bool:
    msg = str(e).lower()
    return ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg) or ("cublas status alloc failed" in msg)

def _recover_after_oom(use_cuda: bool):
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()

def _try_import_qwen_utils():
    try:
        from qwen_vl_utils import process_vision_info  # type: ignore
        return process_vision_info
    except Exception:
        # Minimal fallback: accept {"type":"image","image": <path|PIL.Image>}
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

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class DatasetAdapter:
    @staticmethod
    def load_dataset(path: str) -> List[dict]:
        _, ext = os.path.splitext(path)
        ext = ext.lower()
        if ext == ".jsonl":
            rows = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
            return rows
        else:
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


class ScreenSpotProAdapter(DatasetAdapter):
    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "img_filename" not in item:
            raise KeyError("Dataset item missing 'img_filename'")
        return os.path.join(image_dir, item["img_filename"])

    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")

    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        if "bbox" not in item:
            raise KeyError("Dataset item missing 'bbox'")
        bbox = item["bbox"]
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"bbox must be length-4 list/tuple, got: {bbox}")
        return bbox, "xyxy"

    def get_item_id(self, item: dict) -> str:
        return item.get("img_filename", "unknown")

class ScreenSpotAdapter(DatasetAdapter):
    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "img_filename" not in item:
            raise KeyError("Dataset item missing 'img_filename'")
        return os.path.join(image_dir, "images", item["img_filename"])

    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")

    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        if "bbox" not in item:
            raise KeyError("Dataset item missing 'bbox'")
        bbox = item["bbox"]
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"bbox must be length-4 list/tuple, got: {bbox}")
        return bbox, "xywh"

    def get_item_id(self, item: dict) -> str:
        return item.get("img_filename", "unknown")


class ScreenSpotV2Adapter(DatasetAdapter):
    @staticmethod
    def load_dataset(path: str) -> List[dict]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("samples", [])

    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "filepath" not in item:
            raise KeyError("Dataset item missing 'filepath'")
        filepath = item["filepath"]
        if filepath.startswith("data/"):
            filepath = filepath[5:]
        return os.path.join(image_dir, filepath)

    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")

    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        if "action_detection" not in item or "bounding_box" not in item["action_detection"]:
            raise KeyError("Dataset item missing action_detection.bounding_box")
        bbox = item["action_detection"]["bounding_box"]
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"bbox must be length-4 list/tuple, got: {bbox}")
        return bbox, "ratio_xywh"

    def get_item_id(self, item: dict) -> str:
        return item.get("filepath", item.get("_id", {}).get("$oid", "unknown"))


def get_dataset_adapter(dataset_name: str) -> DatasetAdapter:
    adapters = {
        "screenspot": ScreenSpotAdapter,
        "screenspot_v2": ScreenSpotV2Adapter,
        "screenspot_pro": ScreenSpotProAdapter,
    }
    dataset_name = dataset_name.lower().replace("-", "_")
    if dataset_name not in adapters:
        logger.warning(f"Unknown dataset '{dataset_name}', defaulting to ScreenSpot adapter")
        return ScreenSpotAdapter()
    else:
        return adapters[dataset_name]()


def extract_coord(content: str):
    """Extract predicted (x, y) from model output, preferring <answer>...</answer>."""
    def parse_values_from_text(txt: str):
        m = re.search(r"""['"]coordinate['"]\s*:\s*\[([^\]]+)\]""", txt)
        if not m:
            p = re.search(r'\(\s*([\-+]?\d*\.?\d+)\s*,\s*([\-+]?\d*\.?\d+)\s*\)', txt)
            if p:
                return [float(p.group(1)), float(p.group(2))]
            return None
        nums = re.findall(r"[-+]?\d*\.?\d+", m.group(1))
        if not nums:
            return None
        vals = [float(x) for x in nums]
        if len(vals) >= 2:
            return [vals[0], vals[1]]
        return None

    content_answer_match = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
    values = parse_values_from_text(content_answer_match.group(1)) if content_answer_match else None
    if values is None:
        values = parse_values_from_text(content)
    if not values:
        return {"found": False, "values": [0.0, 0.0]}
    return {"found": True, "values": values}


def convert_bbox_format(bbox: List[float], from_format: str, to_format: str, img_width: int, img_height: int) -> List[float]:
    # First -> absolute xyxy
    if from_format == "ratio_xyxy":
        x1, y1, x2, y2 = bbox
        abs_bbox = [x1 * img_width, y1 * img_height, x2 * img_width, y2 * img_height]
    elif from_format == "ratio_xywh":
        x, y, w, h = bbox
        abs_bbox = [x * img_width, y * img_height, (x + w) * img_width, (y + h) * img_height]
    elif from_format == "xywh":
        x, y, w, h = bbox
        abs_bbox = [x, y, x + w, y + h]
    elif from_format == "xyxy":
        abs_bbox = bbox
    else:
        raise ValueError(f"Unknown from_format: {from_format}")

    # Then to target
    if to_format == "xyxy":
        return abs_bbox
    elif to_format == "xywh":
        x1, y1, x2, y2 = abs_bbox
        return [x1, y1, x2 - x1, y2 - y1]
    elif to_format == "ratio_xyxy":
        x1, y1, x2, y2 = abs_bbox
        return [x1 / img_width, y1 / img_height, x2 / img_width, y2 / img_height]
    elif to_format == "ratio_xywh":
        x1, y1, x2, y2 = abs_bbox
        return [x1 / img_width, y1 / img_height, (x2 - x1) / img_width, (y2 - y1) / img_height]
    else:
        raise ValueError(f"Unknown to_format: {to_format}")


def point_in_bbox_xyxy(px: float, py: float, box):
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def clamp_to_image(px: float, py: float, W: int, H: int):
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p


def get_mpx(width: int, height: int) -> float:
    return (width * height) / 1_000_000.0


def resize_to_mpx(image_path: str, out_dir: str, target_mpx: float, tolerance: float = 0.1) -> Tuple[Optional[str], Tuple[int,int], Tuple[int,int], bool]:
    """Resize to target MPX; return saved path or None if already within tolerance."""
    im = Image.open(image_path).convert("RGB")
    orig_w, orig_h = im.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Invalid image size")
    current_mpx = get_mpx(orig_w, orig_h)
    if abs(current_mpx - target_mpx) / max(current_mpx, target_mpx) <= tolerance:
        return None, (orig_w, orig_h), (orig_w, orig_h), False
    target_pixels = target_mpx * 1_000_000.0
    current_pixels = orig_w * orig_h
    scale = math.sqrt(target_pixels / current_pixels)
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

# ---- Selector (ensemble) loader ----

DEFAULT_BUCKETS = [1.0, 2.0, 4.0, 6.0, 8.0]  # must match training buckets

GEOM_META_KEYS = [
    "width", "height", "megapixels", "aspect_ratio",
    "preprocess_latency_ms", "sr_width", "sr_height", "sr_megapixels", "sr_aspect_ratio"
]


class MLPSelector(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_layers: List[int], num_scales: int):
        super().__init__()
        layers: List[torch.nn.Module] = []
        prev = input_dim
        for h in hidden_layers:
            layers.append(torch.nn.Linear(prev, h))
            layers.append(torch.nn.ReLU(inplace=True))
            prev = h
        layers.append(torch.nn.Linear(prev, num_scales))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def infer_layers_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> List[int]:
    """
    Infer hidden layer sizes from weight shapes of a Sequential MLP:
      net.0.weight -> (h1, in)
      net.2.weight -> (h2, h1)
      net.4.weight -> (K,  h2)
    Return [h1, h2, ...]. If linear-only, returns [].
    """
    weight_keys = [k for k in state_dict.keys() if k.endswith(".weight")]
    def idx(k: str) -> int:
        try:
            return int(k.split(".")[1])
        except Exception:
            return 1 << 30
    weight_keys.sort(key=idx)
    shapes = [state_dict[k].shape for k in weight_keys]
    hidden: List[int] = []
    # For all but the final layer
    for i in range(len(shapes) - 1):
        out_i, in_i = shapes[i]
        hidden.append(int(out_i))
    return hidden

def _read_feature_names_file(path: Path):
    try:
        if path.suffix.lower() == ".json":
            blob = json.load(open(path, "r", encoding="utf-8"))
            if isinstance(blob, dict) and "feature_names" in blob and isinstance(blob["feature_names"], list):
                return [str(x) for x in blob["feature_names"]]
            if isinstance(blob, list):
                return [str(x) for x in blob]
        # fallback .txt (one per line)
        lines = [ln.strip() for ln in open(path, "r", encoding="utf-8") if ln.strip()]
        return lines
    except Exception:
        return None

def try_load_feature_names_from_run_dir(run_dir: str):
    """
    Try to auto-load feature names from the selector run directory.
    Checks (in order):
      run_dir/feature_names.json, run_dir/feature_names.txt,
      run_dir/final_model/feature_names.json, run_dir/final_model/feature_names.txt
    Returns list[str] or None.
    """
    base = Path(run_dir)
    candidates = [
        base / "feature_names.json",
        base / "feature_names.txt",
        base / "final_model" / "feature_names.json",
        base / "final_model" / "feature_names.txt",
    ]
    for c in candidates:
        if c.exists():
            names = _read_feature_names_file(c)
            if names:
                return names
    return None

@dataclass
class FoldSelector:
    model: MLPSelector
    mean: Optional[torch.Tensor]  # (1, D)
    std: Optional[torch.Tensor]   # (1, D)
    device: torch.device

def load_selector_ensemble(run_dir: str, input_dim: int, num_scales: int, device: str = "cpu") -> List[FoldSelector]:
    """
    Backwards-compatible loader:
      - If fold_* checkpoints exist: load as an ensemble (original behavior)
      - Else, if a final single model exists under run_dir/final_model.pt (or run_dir contains final_model.pt):
            load it as a single-fold ensemble.
    Also accepts scaler.{json|npz} with keys: mean/std OR mu/sigma.
    """
    folds: List[FoldSelector] = []
    run_path = Path(run_dir)

    def _load_scaler_json_or_npz(dir_path: Path):
        mean, std = None, None
        scaler_json = dir_path / "scaler.json"
        scaler_npz  = dir_path / "scaler.npz"
        if scaler_json.exists():
            try:
                blob = json.load(open(scaler_json, "r", encoding="utf-8"))
                # prefer explicit keys, but accept either
                if "mean" in blob and "std" in blob:
                    mean = torch.tensor(blob["mean"], dtype=torch.float32)
                    std  = torch.tensor(blob["std"],  dtype=torch.float32)
                elif "mu" in blob and "sigma" in blob:
                    mean = torch.tensor(blob["mu"],    dtype=torch.float32)
                    std  = torch.tensor(blob["sigma"], dtype=torch.float32)
            except Exception:
                pass
        if (mean is None or std is None) and scaler_npz.exists():
            try:
                npz = np.load(scaler_npz)
                # accept either key pair
                if "mean" in npz.files and "std" in npz.files:
                    mean = torch.from_numpy(npz["mean"]).float()
                    std  = torch.from_numpy(npz["std"]).float()
                elif "mu" in npz.files and "sigma" in npz.files:
                    mean = torch.from_numpy(npz["mu"]).float()
                    std  = torch.from_numpy(npz["sigma"]).float()
            except Exception:
                pass
        if mean is not None:
            mean = mean.reshape(1, -1).to(device)
        if std is not None:
            std = std.reshape(1, -1).to(device)
        return mean, std

    # --- Path 1: original ensemble (fold_*/ckpt_best.pt) ---
    fold_dirs = [p for p in sorted(run_path.glob("fold_*")) if (p / "ckpt_best.pt").exists()]
    for fold_dir in fold_dirs:
        ckpt = fold_dir / "ckpt_best.pt"
        sd = torch.load(str(ckpt), map_location="cpu")
        # Accept raw state_dict or {'state_dict': ...}
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            state_dict = sd["state_dict"]
        else:
            state_dict = sd
        hidden_layers = infer_layers_from_state_dict(state_dict)
        model = MLPSelector(input_dim, hidden_layers, num_scales)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        mean, std = _load_scaler_json_or_npz(fold_dir)
        folds.append(FoldSelector(model=model, mean=mean, std=std, device=torch.device(device)))

    if folds:
        return folds

    # --- Path 2: single final model (final_model.pt inside run_dir or run_dir itself) ---
    # Accept either <run_dir>/final_model.pt OR user may pass the final_model folder directly.
    final_candidates = [
        run_path / "final_model.pt",
        run_path,  # in case run_path *is* the final_model.pt path (not a dir) – we’ll guard below
    ]
    final_ckpt = None
    for cand in final_candidates:
        if cand.is_file() and cand.name == "final_model.pt":
            final_ckpt = cand
            final_dir = cand.parent
            break
        elif cand.is_dir() and (cand / "final_model.pt").exists():
            final_ckpt = cand / "final_model.pt"
            final_dir = cand
            break

    if final_ckpt is not None:
        blob = torch.load(str(final_ckpt), map_location="cpu")
        if isinstance(blob, dict) and "state_dict" in blob:
            state_dict = blob["state_dict"]
            mlp_layers = list(blob.get("mlp_layers", []))
        else:
            state_dict = blob
            mlp_layers = infer_layers_from_state_dict(state_dict)

        # Sanity check input dim
        # Grab first linear weight (input dimension)
        wkeys = [k for k in state_dict.keys() if k.endswith(".weight")]
        if not wkeys:
            raise RuntimeError(f"Invalid final model checkpoint (no weights): {final_ckpt}")
        # identify first layer (lowest index in 'net.<idx>.weight')
        def idx_of(k: str):
            try:
                return int(k.split(".")[1])
            except Exception:
                return 1 << 20
        first_w = state_dict[sorted(wkeys, key=idx_of)[0]]
        trained_input_dim = int(first_w.shape[1])
        if trained_input_dim != int(input_dim):
            logger.warning(
                "Selector feature dimension mismatch: trained {trained_input_dim} vs current {input_dim}.\n"
                "Make sure feature_names match training (consider --feature_names_file or feature_names.json in run_dir).\n")

        model = MLPSelector(input_dim, mlp_layers, num_scales)
        model.load_state_dict(state_dict, strict=False)  # strict=False to allow dim/order warnings to surface
        model.to(device)
        model.eval()

        mean, std = _load_scaler_json_or_npz(final_dir)
        folds = [FoldSelector(model=model, mean=mean, std=std, device=torch.device(device))]
        return folds

    raise RuntimeError(f"No fold_* checkpoints or final_model.pt found under: {run_dir}")


# ---- Feature vector builder ----

def build_feature_vector_for_selector(
    pil_image: Image.Image,
    *,
    uigraph_grid_h: int = 14,
    uigraph_grid_w: int = 14,
    uigraph_threshold: Optional[float] = None,
    uigraph_quantile: float = 0.15,
    sr_factor: int = IMAGE_FACTOR,
    sr_min_pixels: int = MIN_PIXELS,
    sr_max_pixels: int = MAX_PIXELS,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Mirrors extract_features.main for a single PIL.Image to produce the dict used in training.
    Returns: (features_with_geom, meta) where meta has timing/sr dims.
    """
    orig_w, orig_h = pil_image.size
    orig_mpx = (orig_w * orig_h) / 1e6
    orig_ar = (orig_w / orig_h) if orig_h else 0.0

    # Smart-resize before features (same as extract_features.py)
    sr_h, sr_w = smart_resize(
        orig_h, orig_w,
        factor=sr_factor,
        min_pixels=sr_min_pixels,
        max_pixels=sr_max_pixels,
    )
    im_sr = pil_image.resize((sr_w, sr_h), resample=Image.BICUBIC)
    sr_mpx = (sr_w * sr_h) / 1e6
    sr_ar = (sr_w / sr_h) if sr_h else 0.0

    t0 = time.perf_counter()
    feats = compute_features(
        im_sr,
        uigraph_grid_h=uigraph_grid_h,
        uigraph_grid_w=uigraph_grid_w,
        uigraph_threshold=uigraph_threshold,
        uigraph_quantile=uigraph_quantile,
    )
    feat_time_ms = (time.perf_counter() - t0) * 1000.0

    full = dict(feats)
    full.update({
        "width": float(orig_w),
        "height": float(orig_h),
        "megapixels": float(orig_mpx),
        "aspect_ratio": float(orig_ar),
        "preprocess_latency_ms": float(feat_time_ms),
        "sr_width": float(sr_w),
        "sr_height": float(sr_h),
        "sr_megapixels": float(sr_mpx),
        "sr_aspect_ratio": float(sr_ar),
    })

    meta = {
        "feature_latency_s": feat_time_ms / 1000.0,
        "sr_width": sr_w, "sr_height": sr_h,
    }
    return full, meta


def ordered_feature_names(feature_dict: Dict[str, float], include_geom: bool = True) -> List[str]:
    names = set(feature_dict.keys())
    if include_geom:
        names.update(GEOM_META_KEYS)
    return sorted(list(names))


def vectorize_features(fdict: Dict[str, float], names: List[str]) -> np.ndarray:
    return np.array([float(fdict.get(k, 0.0)) for k in names], dtype=np.float32)


# ---- Selector inference ----

def selector_predict_bucket(
    folds: List[FoldSelector],
    x_np: np.ndarray,               # (D,)
    bucket_list: List[float],       # len K
) -> Tuple[float, int, List[float]]:
    """Average fold logits, return chosen bucket, index, and softmax probs."""
    x = torch.from_numpy(x_np).unsqueeze(0)
    logits_accum = []
    for f in folds:
        xi = x.to(f.device)
        if f.mean is not None and f.std is not None and f.mean.numel() == xi.shape[1] and f.std.numel() == xi.shape[1]:
            xi = (xi - f.mean) / torch.clamp(f.std, min=1e-8)
        with torch.inference_mode():
            li = f.model(xi).float().cpu()
        logits_accum.append(li)
    logits = torch.stack(logits_accum, dim=0).mean(dim=0)  # (1, K)
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    idx = int(torch.argmax(logits, dim=-1)[0].item())
    return float(bucket_list[idx]), idx, probs

# ---- VLM runner ----
def _pick_cuda_device_from_env() -> int:
    """
    Pick a valid CUDA device index based on common env vars.
    Priority: LOCAL_RANK (DDP) -> CUDA_DEVICE_ID -> GPU_ID -> 0.
    Respects CUDA_VISIBLE_DEVICES remapping because torch.cuda.device_count()
    reflects the visible set within this process.
    """
    device_count = torch.cuda.device_count()
    if device_count <= 0:
        raise RuntimeError("CUDA is required but no CUDA devices are visible.")
    env_candidates = [
        os.getenv("LOCAL_RANK", None),
        os.getenv("CUDA_DEVICE_ID", None),
        os.getenv("GPU_ID", None),
    ]
    for cand in env_candidates:
        if cand is None:
            continue
        try:
            idx = int(cand)
            if 0 <= idx < device_count:
                return idx
        except Exception:
            pass
    return 0


def load_model_and_processors(model_path: str):
    # ---- GPU-only contract ---------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required: this pipeline must never run on CPU.")

    local_rank = _pick_cuda_device_from_env()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # Do NOT pass device_map to avoid Accelerate's CPU sharding & mem warmups
    preferred_dtype = torch.bfloat16
    base_kwargs = dict(torch_dtype=preferred_dtype, trust_remote_code=True)

    # Try to request FlashAttention at init (CUDA only). If unsupported, fall back.
    try:
        kwargs = dict(base_kwargs, attn_implementation="flash_attention_2")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
    except TypeError:
        # Older transformers that don't accept attn_implementation at init
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **base_kwargs)

    # Explicitly place the whole model onto the chosen CUDA device
    model.to(device)

    # Reinforce attention backend post-load (safe if not present)
    try:
        model.config.attn_implementation = "flash_attention_2"
        if hasattr(model, "generation_config"):
            model.generation_config.attn_implementation = "flash_attention_2"
    except Exception:
        pass

    model.eval()
    return model, processor


def run_vlm_once(
    *,
    model,
    processor,
    device: torch.device,
    image_path: str,
    instruction: str,
    max_new_tokens: int,
    orig_w: int,
    orig_h: int,
    gt_xyxy_original: List[float],
    dataset_name: str,
) -> Dict[str, Any]:
    # Prompt (parity with your sweep)
    question_template = (
            f"In this UI screenshot, I want to perform the command '{instruction}'.\n"
            "Please provide the action to perform (enumerate in ['click'])"
            "and the coordinate where the cursor is moved to(integer) if click is performed.\n"
            "Output the final answer in <answer> </answer> tags directly."
            "The output answer format should be as follows:\n"
            "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
            "Please strictly follow the format."
        )

    query = '<image>\n' + question_template
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": query},
        ]}
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    model_device = device
    for k, v in list(inputs.items()):
        if torch.is_tensor(v):
            inputs[k] = v.to(model_device)

    grid_thw = inputs.get('image_grid_thw', None)
    if grid_thw is not None:
        grid_thw = grid_thw[0]
        patch_size = getattr(processor.image_processor, "patch_size", 14)
        model_height = int(grid_thw[1].item() * patch_size)
        model_width  = int(grid_thw[2].item() * patch_size)
    else:
        with Image.open(image_path) as _im:
            model_width, model_height = _im.size

    use_cuda = (device.type == "cuda")
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss

    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=None,
                top_k=None,
                use_cache=True,
            )
        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    except Exception as e:
        if _is_oom_error(e):
            _recover_after_oom(use_cuda)
            return {"oom": True, "error_type": "oom", "latency_s": 0.0, "raw_model_output": "<oom>"}
        raise

    in_ids = inputs["input_ids"]
    gen_trimmed = [out_ids[len(in_ids_i):] for in_ids_i, out_ids in zip(in_ids, generated_ids)]
    gen_tokens = int(gen_trimmed[0].shape[-1]) if gen_trimmed else int(generated_ids.shape[-1])

    response_list = processor.batch_decode(
        gen_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    response = response_list[0] if response_list else ""
    latency = t1 - t0
    mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
    cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024 * 1024)

    # Evaluate in model space: map GT to model frame and check point-in-box
    x1, y1, x2, y2 = [float(v) for v in gt_xyxy_original]
    sx_gt = model_width / float(orig_w)
    sy_gt = model_height / float(orig_h)
    mx1 = max(0, min(int(round(x1 * sx_gt)), model_width - 1))
    my1 = max(0, min(int(round(y1 * sy_gt)), model_height - 1))
    mx2 = max(0, min(int(round(x2 * sx_gt)), model_width - 1))
    my2 = max(0, min(int(round(y2 * sy_gt)), model_height - 1))
    gt_xyxy_model = [mx1, my1, mx2, my2]

    ext = extract_coord(response)
    if not ext["found"]:
        success = False
        pred_mx, pred_my = 0, 0
    else:
        pred_x, pred_y = ext["values"]
        pred_mx, pred_my = clamp_to_image(pred_x, pred_y, model_width, model_height)
        success = point_in_bbox_xyxy(pred_mx, pred_my, gt_xyxy_model)

    gt_cx_m = (gt_xyxy_model[0] + gt_xyxy_model[2]) / 2.0
    gt_cy_m = (gt_xyxy_model[1] + gt_xyxy_model[3]) / 2.0
    dist_px = ((pred_mx - gt_cx_m) ** 2 + (pred_my - gt_cy_m) ** 2) ** 0.5
    tps = (gen_tokens / latency) if latency > 0 else 0.0

    return {
        "oom": False, "success": bool(success),
        "latency_s": float(latency),
        "tokens_per_s": float(tps),
        "generated_tokens": int(gen_tokens),
        "model_width": int(model_width),
        "model_height": int(model_height),
        "cpu_mem_MB": float(cpu_mem_mb),
        "raw_model_output": response,
        "pred_point_model_pixels": [int(pred_mx), int(pred_my)],
        "gt_bbox_xyxy_model": gt_xyxy_model,
        "dist_to_gt_center_pixels": float(dist_px),
    }

# ---- Driver + baseline pairing ----

@dataclass
class SampleRow:
    image_id: str
    instruction: str
    image_path: str
    orig_w: int
    orig_h: int
    gt_xyxy_original: List[float]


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


def load_baseline_no_resize(unmodified_dir: str, test_name: str) -> Dict[str, Dict[str, Any]]:
    """
    Load a JSONL from a prior run and select the 'no-resize' record (was_resized == False).
    """
    infer_dir = Path(unmodified_dir)
    candidates = list(infer_dir.rglob(f"prediction_results_{test_name}.jsonl"))
    if not candidates:
        candidates = list(infer_dir.rglob(f"*{test_name}*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No prior JSONL for test_name='{test_name}' under {unmodified_dir}")
    jsonl_path = candidates[0]
    baseline: Dict[str, Dict[str, Any]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            iid = r.get("image_id", "")
            if not iid:
                continue
            if r.get("was_resized", True) is False:
                baseline[iid] = r
            else:
                # fallback: keep first record per id if no explicit no-resize available
                if iid not in baseline:
                    baseline[iid] = r
    return baseline


def build_argparser():
    p = argparse.ArgumentParser()
    # Dataset + VLM model
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL")
    p.add_argument("--image_path", type=str, required=True, help="Folder with images referenced by test_json (for 'screenspot' pass the parent folder that contains 'images/')")
    p.add_argument("--test_json", type=str, required=True, help="Path to dataset json/jsonl")
    p.add_argument("--test_name", type=str, required=True, help="Used to name result files")
    p.add_argument("--output_dir", type=str, default=None, help="Output dir (default: <model_path>/infer)")
    p.add_argument("--dataset_name", type=str, default="screenspot",
                   choices=["screenspot", "screenspot_v2", "screenspot_pro"])
    p.add_argument("--benchmark_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=1024)

    # Buckets / selector
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated MPX buckets. MUST match training buckets.")
    p.add_argument("--selector_run_dir", type=str, required=True,
                   help="Path to train_selector.py run root (contains fold_*/ckpt_best.pt and scaler.json)")

    # Optional baseline reuse
    p.add_argument("--unmodified_run_dir", type=str, default=None,
                   help="Path to a prior baseline (no-resize) run directory. If not provided, baseline is computed on the fly.")

    # Feature extraction knobs (kept identical to extract_features.py defaults)
    p.add_argument("--uigraph_grid_h", type=int, default=14)
    p.add_argument("--uigraph_grid_w", type=int, default=14)
    p.add_argument("--uigraph_threshold", type=float, default=None)
    p.add_argument("--uigraph_quantile", type=float, default=0.15)
    p.add_argument("--sr_factor", type=int, default=IMAGE_FACTOR)
    p.add_argument("--sr_min_pixels", type=int, default=MIN_PIXELS)
    p.add_argument("--sr_max_pixels", type=int, default=MAX_PIXELS)

    # If you pinned a feature subset during training, provide names to match exact order/dimension.
    p.add_argument("--feature_names_file", type=str, default=None,
                   help="Optional text file with feature names (one per line). If omitted, names are auto-derived from the first sample.")

    return p


def main():
    args = build_argparser().parse_args()
    random.seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Please run on a machine with an available CUDA device.")

    # Parse buckets
    bucket_list = [float(x) for x in args.mpx_buckets.split(",") if x.strip()]
    num_scales = len(bucket_list)

    # Output dirs/files
    if args.output_dir:
        out_dir = ensure_dir(args.output_dir)
    else:
        out_dir = ensure_dir(os.path.join(args.model_path, "infer"))
    run_dir = ensure_dir(os.path.join(out_dir, f"selector_run_{args.test_name}"))
    per_item_path = os.path.join(run_dir, f"selector_results_{args.test_name}.jsonl")
    summary_path   = os.path.join(run_dir, f"selector_summary_{args.test_name}.json")

    # Resolve baseline source:
    # 1) If --unmodified_run_dir provided and contains prediction_results_<test_name>.jsonl -> use it
    # 2) Else if ./baseline/ (next to this script) contains prediction_results_<test_name>.jsonl -> use it
    # 3) Else: create ./baseline/ and write baseline there during this run
    default_baseline_dir = ensure_dir(os.path.join(SCRIPT_DIR, "baseline"))
    baseline_dir_used: Optional[str] = None
    baseline_by_id: Dict[str, Dict[str, Any]] = {}
    baseline_out_f = None  # file handle if we need to create baseline now

    def _try_load_baseline(dir_path: str) -> Optional[Dict[str, Dict[str, Any]]]:
        try:
            blob = load_baseline_no_resize(dir_path, args.test_name)
            return blob
        except Exception:
            return None

    if args.unmodified_run_dir:
        loaded = _try_load_baseline(args.unmodified_run_dir)
        if loaded:
            baseline_by_id = loaded
            baseline_dir_used = args.unmodified_run_dir
            logger.info(f"Loaded baseline from --unmodified_run_dir: {args.unmodified_run_dir} "
                        f"({len(baseline_by_id)} items)")
        else:
            logger.warning(f"--unmodified_run_dir provided but no usable baseline found: {args.unmodified_run_dir}")

    if not baseline_by_id:
        loaded = _try_load_baseline(default_baseline_dir)
        if loaded:
            baseline_by_id = loaded
            baseline_dir_used = default_baseline_dir
            logger.info(f"Loaded baseline from default cache: {default_baseline_dir} "
                        f"({len(baseline_by_id)} items)")

    if not baseline_by_id:
        # Prepare to write a fresh baseline into ./baseline/
        baseline_dir_used = default_baseline_dir
        ensure_dir(baseline_dir_used)
        baseline_out_path = os.path.join(baseline_dir_used, f"prediction_results_{args.test_name}.jsonl")
        # Use append to allow multiple partial runs; duplicates are harmless because we de-dup by image_id in-memory
        baseline_out_f = open(baseline_out_path, "a", encoding="utf-8")
        logger.info(f"No existing baseline found; will compute and write to: {baseline_out_path}")

    # Load dataset & parse items
    adapter = get_dataset_adapter(args.dataset_name)
    raw = adapter.load_dataset(args.test_json)
    if args.benchmark_size is not None and args.benchmark_size > 0:
        n = min(args.benchmark_size, len(raw))
        rng = random.Random(args.seed)
        data = rng.sample(raw, n)
    else:
        data = raw

    if not data:
        logger.warning("No samples to process.")
        if baseline_out_f is not None:
            baseline_out_f.close()
        return

    rows: List[SampleRow] = []
    for item in data:
        try:
            img_path = adapter.get_image_path(item, args.image_path)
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

    if not rows:
        logger.warning("No valid samples after parsing.")
        if baseline_out_f is not None:
            baseline_out_f.close()
        return

    # Load VLM
    model, processor = load_model_and_processors(args.model_path)
    device = next(model.parameters()).device

    # Helper to persist a minimal baseline record (no-resize) if we are creating baseline now
    def _write_baseline_record(item_row: SampleRow, vlm_rec: Dict[str, Any]) -> None:
        if baseline_out_f is None:
            return
        base_line = {
            "image_id": item_row.image_id,
            "instruction": item_row.instruction,
            "raw_model_output": vlm_rec.get("raw_model_output", ""),
            "pred_result": vlm_rec.get("success", False),
            "latency_s": vlm_rec.get("latency_s", 0.0),
            "was_resized": False,
            "dataset_name": args.dataset_name,
        }
        baseline_out_f.write(json.dumps(base_line) + "\n")
        baseline_out_f.flush()

    # Baseline helper
    def run_baseline_if_needed(r: SampleRow) -> Optional[Dict[str, Any]]:
        if r.image_id in baseline_by_id:
            return baseline_by_id[r.image_id]
        # Run original (no resize)
        rec = run_vlm_once(
            model=model, processor=processor, device=device,
            image_path=r.image_path,
            instruction=r.instruction,
            max_new_tokens=args.max_new_tokens,
            orig_w=r.orig_w, orig_h=r.orig_h,
            gt_xyxy_original=r.gt_xyxy_original,
            dataset_name=args.dataset_name,
        )
        _write_baseline_record(r, rec)
        return rec

    feature_names = None
    if args.feature_names_file and os.path.isfile(args.feature_names_file):
        with open(args.feature_names_file, "r", encoding="utf-8") as f:
            feature_names = [ln.strip() for ln in f if ln.strip()]

    if feature_names is None:
        # Try auto-detect from selector_run_dir (works with new final_model export)
        auto_names = try_load_feature_names_from_run_dir(args.selector_run_dir)
        if auto_names:
            feature_names = list(auto_names)

    if feature_names is None:
        # Fallback: derive from first sample
        with Image.open(rows[0].image_path) as im0:
            fd0, _ = build_feature_vector_for_selector(
                im0,
                uigraph_grid_h=args.uigraph_grid_h,
                uigraph_grid_w=args.uigraph_grid_w,
                uigraph_threshold=args.uigraph_threshold,
                uigraph_quantile=args.uigraph_quantile,
                sr_factor=args.sr_factor,
                sr_min_pixels=args.sr_min_pixels,
                sr_max_pixels=args.sr_max_pixels,
            )
        feature_names = ordered_feature_names(fd0, include_geom=True)

    input_dim = len(feature_names)

    # Always run selector on GPU
    selector_device = str(device)
    folds = load_selector_ensemble(
        args.selector_run_dir, input_dim=input_dim, num_scales=num_scales, device=selector_device)

    # Main loop
    tmp_img_dir = os.path.join(run_dir, "_tmp_resized")
    ensure_dir(tmp_img_dir)

    per_item_records: List[Dict[str, Any]] = []
    sel_latencies: List[float] = []
    feat_latencies: List[float] = []
    model_latencies: List[float] = []
    e2e_latencies: List[float] = []
    successes: int = 0
    n_items: int = 0

    model_lat_deltas: List[float] = []
    e2e_lat_deltas: List[float] = []
    acc_pairs: List[Tuple[bool, bool]] = []

    pbar = tqdm(total=len(rows), desc="Selector benchmark")
    with open(per_item_path, "w", encoding="utf-8") as out_f:
        for r in rows:
            n_items += 1
            # Baseline (load or run)
            base_rec = run_baseline_if_needed(r)
            baseline_by_id[r.image_id] = base_rec

            # Features
            with Image.open(r.image_path) as im:
                t0_feat = time.perf_counter()
                fdict, meta = build_feature_vector_for_selector(
                    im,
                    uigraph_grid_h=args.uigraph_grid_h,
                    uigraph_grid_w=args.uigraph_grid_w,
                    uigraph_threshold=args.uigraph_threshold,
                    uigraph_quantile=args.uigraph_quantile,
                    sr_factor=args.sr_factor,
                    sr_min_pixels=args.sr_min_pixels,
                    sr_max_pixels=args.sr_max_pixels,
                )
                feat_s = (time.perf_counter() - t0_feat)

            # Vectorize in the same order as training
            x_np = vectorize_features(fdict, feature_names)

            # Selector
            t0_sel = time.perf_counter()
            chosen_bucket, chosen_idx, probs = selector_predict_bucket(folds, x_np, bucket_list=bucket_list)
            sel_s = (time.perf_counter() - t0_sel)

            # Resize to chosen bucket and run VLM
            resized_path, (ow, oh), (nw, nh), was_resized = resize_to_mpx(
                r.image_path, out_dir=tmp_img_dir, target_mpx=chosen_bucket, tolerance=0.1
            )
            if resized_path is None:
                resized_path = r.image_path

            vlm_rec = run_vlm_once(
                model=model, processor=processor, device=device,
                image_path=resized_path,
                instruction=r.instruction,
                max_new_tokens=args.max_new_tokens,
                orig_w=r.orig_w, orig_h=r.orig_h,
                gt_xyxy_original=r.gt_xyxy_original,
                dataset_name=args.dataset_name,
            )
            model_s = float(vlm_rec.get("latency_s", 0.0))
            success = bool(vlm_rec.get("success", False))
            successes += int(success)

            e2e_s = feat_s + sel_s + model_s

            feat_latencies.append(feat_s)
            sel_latencies.append(sel_s)
            model_latencies.append(model_s)
            e2e_latencies.append(e2e_s)

            # Pair with baseline if available & valid
            base_ok = (base_rec is not None) and (not base_rec.get("oom", False))
            base_model_s = float(base_rec.get("latency_s", 0.0)) if base_ok else None
            base_success = bool(base_rec.get("pred_result", base_rec.get("success", False))) if base_ok else None
            if base_ok:
                model_lat_deltas.append(model_s - base_model_s)
                e2e_lat_deltas.append(e2e_s - base_model_s)
                acc_pairs.append((base_success, success))

            rec = {
                "image_id": r.image_id,
                "instruction": r.instruction,
                "raw_model_input_image_path": resized_path,
                "original_image_size": [r.orig_w, r.orig_h],
                "selector_feature_latency_s": feat_s,
                "selector_inference_latency_s": sel_s,
                "model_latency_s": model_s,
                "end_to_end_latency_s": e2e_s,
                "selected_bucket_mpx": chosen_bucket,
                "selected_index": chosen_idx,
                "selector_probs": probs,
                "was_resized": bool(was_resized),
                "success": success,
                "dataset_name": args.dataset_name,
                "pred_point_model_pixels": vlm_rec.get("pred_point_model_pixels"),
                "gt_bbox_xyxy_model": vlm_rec.get("gt_bbox_xyxy_model"),
                "dist_to_gt_center_pixels": vlm_rec.get("dist_to_gt_center_pixels"),
                "raw_model_output": vlm_rec.get("raw_model_output", ""),
            }
            if base_ok:
                rec["baseline"] = {
                    "model_latency_s": base_model_s,
                    "success": base_success,
                    "was_resized": False,
                }

            out_f.write(json.dumps(rec) + "\n")
            pbar.update(1)
    pbar.close()

    if baseline_out_f is not None:
        baseline_out_f.close()
        logger.info(f"Wrote baseline records to default cache: {baseline_dir_used}")

    # Aggregates
    total = n_items
    selector_acc = (successes / total) if total > 0 else 0.0
    lat_avg = (sum(model_latencies) / len(model_latencies)) if model_latencies else 0.0
    lat_p50 = percentile(model_latencies, 50.0)
    lat_p95 = percentile(model_latencies, 95.0)

    feat_avg = (sum(feat_latencies) / len(feat_latencies)) if feat_latencies else 0.0
    sel_avg  = (sum(sel_latencies)  / len(sel_latencies))  if sel_latencies  else 0.0
    e2e_avg  = (sum(e2e_latencies)  / len(e2e_latencies))  if e2e_latencies  else 0.0

    if model_lat_deltas:
        model_delta_avg = float(sum(model_lat_deltas) / len(model_lat_deltas))
        e2e_delta_avg   = float(sum(e2e_lat_deltas) / len(e2e_lat_deltas))
        base_true = sum(1 for b, _ in acc_pairs if b)
        sel_true  = sum(1 for _, s in acc_pairs if s)
        paired_n  = len(acc_pairs)
        base_acc_paired = (base_true / paired_n) if paired_n else 0.0
        sel_acc_paired  = (sel_true  / paired_n) if paired_n else 0.0
        acc_delta = sel_acc_paired - base_acc_paired
    else:
        model_delta_avg = 0.0
        e2e_delta_avg   = 0.0
        acc_delta = 0.0

    summary = {
        "samples": total,
        "selector_accuracy": selector_acc,
        "selector_model_latency_avg_s": lat_avg,
        "selector_model_latency_p50_s": lat_p50,
        "selector_model_latency_p95_s": lat_p95,
        "selector_feature_latency_avg_s": feat_avg,
        "selector_inference_latency_avg_s": sel_avg,
        "selector_end_to_end_latency_avg_s": e2e_avg,
        "paired_count": len(model_lat_deltas),
        "delta_model_latency_avg_s": model_delta_avg,
        "delta_end_to_end_latency_avg_s": e2e_delta_avg,
        "delta_accuracy": acc_delta,
        "buckets_mpx": bucket_list,
        "selector_run_dir": args.selector_run_dir,
        "unmodified_run_dir": args.unmodified_run_dir,
        "baseline_dir_used": baseline_dir_used,
        "model_path": args.model_path,
        "test_name": args.test_name,
        "dataset_name": args.dataset_name,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved per-item results: {per_item_path}")
    logger.info(f"Saved summary:         {summary_path}")


if __name__ == "__main__":
    main()