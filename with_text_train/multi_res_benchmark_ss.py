import argparse
import json
import logging
import os
import re
import gc
import sys
from pathlib import Path
import time
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from PIL import Image
import psutil
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

def _first_existing(candidates):
    """Return first path that exists; else None."""
    for p in candidates:
        try:
            if os.path.exists(p):
                return p
        except Exception:
            pass
    return None

def _ensure_string(field_name, value):
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string, got {type(value).__name__}: {repr(value)[:160]}")
    return value

def _raise_not_found_debug(candidates):
    msg = " | ".join(str(Path(c).resolve()) for c in candidates)
    raise FileNotFoundError(f"Image not found. Tried: {msg}")

def _is_oom_error(e: Exception) -> bool:
    """
    Detect common OOM error strings from PyTorch/CUDA backends.
    RuntimeError is the usual type; cuda OOM substrings are stable triggers.
    """
    msg = str(e).lower()
    return ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg) or ("cublas status alloc failed" in msg)

def _recover_after_oom(use_cuda: bool):
    """
    Best-effort memory cleanup so subsequent samples can run.
    """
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
        # Minimal local fallback: supports image paths only.
        def _fallback(messages):
            image_inputs = []
            for m in messages:
                for c in m.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "image":
                        img = c.get("image")
                        if isinstance(img, Image.Image):
                            image_inputs.append(img)
                        else:
                            # assume it's a path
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
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
            return rows
        else:
            with open(path, "r") as f:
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
        rel = _ensure_string("img_filename", item["img_filename"])
        # Support either image_dir == <root> or <root>/images
        cand = [
            os.path.join(image_dir, rel),
            os.path.join(image_dir, "images", rel),
        ]
        hit = _first_existing(cand)
        if hit:
            return hit
        _raise_not_found_debug(cand)
    
    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")
    
    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        if "bbox" not in item:
            raise KeyError("Dataset item missing 'bbox'")
        bbox = item["bbox"]
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"bbox must be length-4 list/tuple, got: {bbox}")
        return bbox, "xyxy"  # ScreenSpot-Pro uses XYXY format

    def get_item_id(self, item: dict) -> str:
        return item.get("img_filename", "unknown")

class ScreenSpotAdapter(DatasetAdapter):    
    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "img_filename" not in item:
            raise KeyError("Dataset item missing 'img_filename'")
        rel = _ensure_string("img_filename", item["img_filename"])
        # Prefer an existing path; support:
        #   image_dir == <root>           -> <root>/images/<rel>
        #   image_dir == <root>/images    -> <root>/images/<rel>
        # Avoid duplicating "images/images".
        cand = [
            os.path.join(image_dir, rel),                       # if image_dir already ends at .../images
            os.path.join(image_dir, "images", rel),             # if image_dir is the parent of 'images'
        ]
        hit = _first_existing(cand)
        if hit:
            return hit
        _raise_not_found_debug(cand)
    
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
        """Override to handle the samples.json structure"""
        with open(path, "r") as f:
            data = json.load(f)
            return data.get("samples", [])
    
    def get_image_path(self, item: dict, image_dir: str) -> str:
        if "filepath" not in item:
            raise KeyError("Dataset item missing 'filepath'")
        filepath = _ensure_string("filepath", item["filepath"])
        # Try both layouts: image_dir == .../data  OR parent of 'data'
        if filepath.startswith("data/"):
            candidate1 = os.path.join(image_dir, filepath[5:])  # if image_dir already == .../data
            candidate2 = os.path.join(image_dir, filepath)      # if image_dir == parent of data
            hit = _first_existing([candidate1, candidate2])
            if hit:
                return hit
            _raise_not_found_debug([candidate1, candidate2])
        joined = os.path.join(image_dir, filepath)
        if os.path.exists(joined):
            return joined
        _raise_not_found_debug([joined])
    
    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")
    
    def get_ground_truth(self, item: dict) -> Tuple[List[float], str]:
        if "action_detection" not in item or "bounding_box" not in item["action_detection"]:
            raise KeyError("Dataset item missing action_detection.bounding_box")
        bbox = item["action_detection"]["bounding_box"]
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError(f"bbox must be length-4 list/tuple, got: {bbox}")
        # ScreenSpot-v2 uses normalized XYWH format (ratios)
        return bbox, "ratio_xywh"

    def get_item_id(self, item: dict) -> str:
        return item.get("filepath", item.get("_id", {}).get("$oid", "unknown"))

def get_dataset_adapter(dataset_name: str) -> DatasetAdapter:
    """Factory function to get the appropriate dataset adapter"""
    adapters = {
        "screenspot": ScreenSpotAdapter,
        "screenspot_v2": ScreenSpotV2Adapter,
        "screenspot_pro": ScreenSpotProAdapter,
    }
    
    dataset_name = dataset_name.lower().replace("-", "_")
    if dataset_name not in adapters:
        logger.warning(f"Unknown dataset '{dataset_name}', using default ScreenSpot adapter")
        return ScreenSpotAdapter()
    
    return adapters[dataset_name]()


def extract_coord(content: str):
    """
    Extract a predicted point from the model output, preferring <answer>...</answer>.
    UI-R1 format is: <answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>
    Returns: {found, values:[x,y]}
    """
    def parse_values_from_text(txt: str):
        # 1) Try JSON-ish parse of the coordinate array (single or double quotes)
        m = re.search(r"""["']coordinate["']\s*:\s*\[([^\]]+)\]""", txt)
        if not m:
            # 2) Fallback: first (x, y) pair in text
            p = re.search(r'\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', txt)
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


def convert_bbox_format(bbox: List[float], from_format: str, to_format: str, 
                        img_width: int, img_height: int) -> List[float]:
    """Convert between different bbox formats"""
    if from_format == to_format:
        return bbox
    
    # First convert to absolute xyxy
    if from_format == "ratio_xyxy":
        x1, y1, x2, y2 = bbox
        abs_bbox = [x1 * img_width, y1 * img_height, x2 * img_width, y2 * img_height]
    elif from_format == "ratio_xywh":
        x, y, w, h = bbox
        abs_bbox = [x * img_width, y * img_height, 
                   (x + w) * img_width, (y + h) * img_height]
    elif from_format == "xywh":
        x, y, w, h = bbox
        abs_bbox = [x, y, x + w, y + h]
    elif from_format == "xyxy":
        abs_bbox = bbox
    else:
        raise ValueError(f"Unknown from_format: {from_format}")
    
    # Then convert to target format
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
        return [x1 / img_width, y1 / img_height, 
               (x2 - x1) / img_width, (y2 - y1) / img_height]
    else:
        raise ValueError(f"Unknown to_format: {to_format}")


def point_in_bbox_xyxy(px: float, py: float, box):
    """xyxy helper"""
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def clamp_to_image(px: float, py: float, W: int, H: int):
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def get_mpx(width: int, height: int) -> float:
    """Calculate megapixels from width and height."""
    return (width * height) / 1_000_000

def find_mpx_bucket(mpx: float, buckets: List[float], tolerance: float = 0.15) -> float:
    """
    Find which bucket a given mpx value falls into.
    Returns the bucket value if within tolerance, otherwise returns the actual mpx.
    """
    for bucket in buckets:
        if abs(mpx - bucket) / bucket <= tolerance:
            return bucket
    # If it doesn't fit any bucket, return the closest one
    return min(buckets, key=lambda x: abs(x - mpx))

def resize_to_mpx(image_path: str, out_dir: str, target_mpx: float, 
                  tolerance: float = 0.1) -> Tuple[Optional[str], Tuple[int,int], Tuple[int,int], bool]:
    """
    Resize image to target megapixels while maintaining aspect ratio.
    If the image is already within tolerance of the target, returns None as the path.
    Returns: (new_image_path, (orig_w, orig_h), (new_w, new_h), was_resized)
    """
    im = Image.open(image_path).convert("RGB")
    orig_w, orig_h = im.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Invalid image size")
    
    current_mpx = get_mpx(orig_w, orig_h)
    
    # Check if already at target resolution (within tolerance)
    if abs(current_mpx - target_mpx) / max(current_mpx, target_mpx) <= tolerance:
        return None, (orig_w, orig_h), (orig_w, orig_h), False
    
    # Calculate scale factor to reach target megapixels
    target_pixels = target_mpx * 1_000_000
    current_pixels = orig_w * orig_h
    scale = math.sqrt(target_pixels / current_pixels)
    
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    
    # Use appropriate resampling filter
    resample = Image.BOX if scale < 1.0 else Image.BILINEAR
    im = im.resize((new_w, new_h), resample=resample)
    
    out_dir = ensure_dir(out_dir)
    base = os.path.basename(image_path)
    root, ext = os.path.splitext(base)
    out_path = os.path.join(out_dir, f"{root}_{target_mpx}mpx{ext}")
    im.save(out_path)
    
    return out_path, (orig_w, orig_h), (new_w, new_h), True

@dataclass
class SampleMetrics:
    image_id: str
    instruction: str
    original_image_size: Tuple[int, int]
    resized_image_size: Tuple[int, int]
    text_input_tokens: int
    text_input_chars: int
    generated_tokens: int
    latency_s: float
    tokens_per_s: float
    gpu_mem_MB: Optional[float]
    cpu_mem_MB: Optional[float]
    success: bool
    # Store GT in both spaces for clarity
    gt_bbox_xyxy_original: List[float]
    gt_bbox_xyxy_model: List[float]
    # Distance in model (evaluation) space
    dist_to_gt_center_pixels: float
    raw_model_output: str
    raw_model_input_text: str
    raw_model_input_image_path: str
    # New fields for multi-resolution
    was_resized: bool
    original_mpx_bucket: float
    resized_mpx_bucket: float
    dataset_name: str

def load_model_and_processors(model_path: str) -> Tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # dtype per device
    preferred_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    kwargs = dict(torch_dtype=preferred_dtype, device_map="auto", trust_remote_code=True)
    try:
        kwargs["attn_implementation"] = "flash_attention_2"
    except Exception:
        pass

    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
    model.eval()
    return model, processor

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


def run(args):
    model, processor = load_model_and_processors(args.model_path)

    # Get dataset adapter
    adapter = get_dataset_adapter(args.dataset_name)
    
    # Parse mpx buckets from argument
    mpx_buckets = [float(x) for x in args.mpx_buckets.split(',')]
    
    if args.output_dir:
        infer_dir = ensure_dir(args.output_dir)
    else:
        infer_dir = ensure_dir(os.path.join(args.model_path, 'infer'))
    ensure_dir(infer_dir)
    output_file = os.path.join(infer_dir, f'prediction_results_{args.test_name}.jsonl')
    summary_file = os.path.join(infer_dir, f'benchmark_summary_{args.test_name}.json')
    tmp_img_dir = os.path.join(infer_dir, "_tmp_resized")

    # Load dataset
    all_data = adapter.load_dataset(args.test_json)

    # Fair selection: first N globally, then (optionally) shard
    if args.benchmark_size is not None and args.benchmark_size > 0:
        n = min(args.benchmark_size, len(all_data))
        rng = random.Random(args.seed)
        data = rng.sample(all_data, n)
    else:
        data = all_data

    logger.info(f"Total selected samples: {len(data)}")
    logger.info(f"Using dataset adapter: {args.dataset_name}")
    if len(data) == 0:
        logger.warning("No samples to process.")
        return

    # Derive runtime device from model parameters (handles device_map="auto"/cpu/gpu)
    device = next(model.parameters()).device
    use_cuda = (device.type == "cuda")
    # GPU mem stats reset if CUDA
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    per_sample: List[SampleMetrics] = []
    errors = 0
    correct = 0
    latencies = []
    oom_samples = 0
    mems_gpu = []
    mems_cpu = []

    # Calculate total iterations for progress bar
    total_iterations = 0
    for item in data:
        try:
            image_path = adapter.get_image_path(item, args.image_path)
            im = Image.open(image_path)
            orig_mpx = get_mpx(*im.size)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
            
            # Count how many resolutions we'll test
            test_buckets = [orig_bucket]  # Always test original
            for bucket in mpx_buckets:
                if bucket not in test_buckets:
                    test_buckets.append(bucket)
            total_iterations += len(test_buckets)
        except Exception as e:
            logger.warning(f"Error calculating iterations for item: {e}")
            total_iterations += len(mpx_buckets)  # Estimate
    
    pbar = tqdm(total=total_iterations, desc="Processing images at multiple resolutions")
    
    # Iterate through each data item
    for item in data:
        try:
            # Get item information using adapter
            image_path = adapter.get_image_path(item, args.image_path)
            # Make early failure modes self-explanatory
            if not isinstance(image_path, str):
                raise TypeError(f"Adapter returned a non-string image path: {type(image_path).__name__}")
            try:
                # Touch file early to surface FileNotFound with the exact path
                _ = Path(image_path).resolve()
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"Image not found at: {Path(image_path).resolve()}")
            except Exception as e:
                raise
            task_prompt = adapter.get_instruction(item)
            gt_bbox_raw, bbox_format = adapter.get_ground_truth(item)
            item_id = adapter.get_item_id(item)
            
            if not task_prompt:
                logger.warning(f"Empty instruction for item {item_id}, skipping")
                continue
            
            # Get original image dimensions and mpx
            im = Image.open(image_path)
            orig_w, orig_h = im.size
            orig_mpx = get_mpx(orig_w, orig_h)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
            
            # Convert ground truth bbox to absolute xyxy format
            gt_xyxy = convert_bbox_format(gt_bbox_raw, bbox_format, "xyxy", orig_w, orig_h)
            x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
            
            # Validate bbox
            if not (x2 > x1 and y2 > y1):
                logger.warning(f"Invalid bbox for {item_id}: {gt_xyxy}")
                continue
                
            # Clamp to original image bounds
            x1 = max(0, min(int(round(x1)), orig_w - 1))
            y1 = max(0, min(int(round(y1)), orig_h - 1))
            x2 = max(0, min(int(round(x2)), orig_w - 1))
            y2 = max(0, min(int(round(y2)), orig_h - 1))
            gt_xyxy_original = [x1, y1, x2, y2]
            
            # Determine which resolutions to test
            test_configs = []
            
            # Always test original resolution first
            test_configs.append({
                'target_mpx': orig_mpx,
                'mpx_bucket': orig_bucket,
                'is_original': True
            })
            
            # Test other buckets
            for bucket in mpx_buckets:
                # Skip if this bucket is already covered by the original
                if abs(orig_mpx - bucket) / max(orig_mpx, bucket) > 0.1:
                    test_configs.append({
                        'target_mpx': bucket,
                        'mpx_bucket': bucket,
                        'is_original': False
                    })
            
            # Process each resolution configuration
            for config in test_configs:
                pbar.update(1)
                
                # Prepare the image at the target resolution
                if config['is_original']:
                    resized_path = image_path
                    resized_w, resized_h = orig_w, orig_h
                    was_resized = False
                    resized_mpx_bucket = orig_bucket
                else:
                    resized_result = resize_to_mpx(
                        image_path, 
                        out_dir=tmp_img_dir, 
                        target_mpx=config['target_mpx'],
                        tolerance=0.1
                    )
                    resized_path_or_none, _, (resized_w, resized_h), was_resized = resized_result
                    
                    # Skip if image is already at this resolution
                    if resized_path_or_none is None:
                        continue
                        
                    resized_path = resized_path_or_none
                    resized_mpx_bucket = config['mpx_bucket']
                
                # Prompt variants
                if args.think:
                    question_template = (
                        f"In this UI screenshot, I want to perform the command '{task_prompt}'.\n"
                        "Please provide the action to perform (enumerate in ['click', 'scroll']) and the coordinate where the cursor is moved to(integer) if click is performed.\n"
                        "Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
                        "The output answer format should be as follows:\n"
                        "<think> ... </think> <answer>[{'action': enum['click', 'scroll'], 'coordinate': [x, y]}]</answer>\n"
                        "Please strictly follow the format."
                    )
                else:
                    question_template = (
                        f"In this UI screenshot, I want to perform the command '{task_prompt}'.\n"
                        "Please provide the action to perform (enumerate in ['click'])"
                        "and the coordinate where the cursor is moved to(integer) if click is performed.\n"
                        "Output the final answer in <answer> </answer> tags directly."
                        "The output answer format should be as follows:\n"
                        "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
                        "Please strictly follow the format."
                    )

                query = '<image>\n' + question_template

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": resized_path},
                            {"type": "text", "text": query},
                        ],
                    }
                ]

                try:
                    # Build raw serialized text
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

                    # Process images/videos for Qwen2.5-VL
                    image_inputs, video_inputs = process_vision_info(messages)

                    inputs = processor(
                        text=[text],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    )

                    # Ensure *all* tensors are on the same device as the model.
                    model_device = device  # already derived from model params above
                    for k, v in list(inputs.items()):
                        if torch.is_tensor(v):
                            inputs[k] = v.to(model_device)

                    # Read back resized shape from grid (Qwen2.5-VL specific)
                    grid_thw = inputs.get('image_grid_thw', None)
                    if grid_thw is not None:
                        grid_thw = grid_thw[0]
                        # patch_size exists on Qwen image processor
                        patch_size = getattr(processor.image_processor, "patch_size", 14)
                        model_height = int(grid_thw[1].item() * patch_size)
                        model_width  = int(grid_thw[2].item() * patch_size)
                    else:
                        model_width, model_height = resized_w, resized_h

                    # Memory snapshot before
                    if use_cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        mem_before_gpu = torch.cuda.memory_allocated()
                        mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss
                    else:
                        mem_before_gpu = 0
                        mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss

                    # Generation (with OOM guard)
                    t0 = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            generated_ids = model.generate(
                                **inputs,
                                max_new_tokens=args.max_new_tokens,
                                do_sample=False,           # deterministic eval
                                temperature=1.0,           # guard against odd defaults
                                top_p=None,
                                top_k=None,
                                use_cache=True,
                            )
                        if use_cuda:
                            torch.cuda.synchronize()
                        t1 = time.perf_counter()
                    except Exception as e:
                        if _is_oom_error(e):
                            logger.warning(f"OOM during generate() on {item_id} at {resized_mpx_bucket}mpx: {e}")
                            _recover_after_oom(use_cuda)
                            errors += 1
                            oom_samples += 1
                            # Emit a minimal-but-consistent record for downstream consumers.
                            record = {
                                "image_id": item_id,
                                "instruction": task_prompt,
                                "raw_model_input_text": text,
                                "raw_model_input_image_path": resized_path,
                                "original_image_size": [orig_w, orig_h],
                                "resized_image_size": [model_width, model_height],
                                "raw_model_output": "<oom>",
                                "pred_result": False,
                                "oom": True,
                                "error_type": "oom",
                                "text_input_tokens": int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0,
                                "text_input_chars": len(text),
                                "generated_tokens": 0,
                                "latency_s": 0.0,
                                "tokens_per_s": 0.0,
                                "gpu_mem_MB": None,
                                "cpu_mem_MB": None,
                                "was_resized": was_resized,
                                "original_mpx_bucket": orig_bucket,
                                "resized_mpx_bucket": resized_mpx_bucket,
                                "dataset_name": args.dataset_name,
                            }
                            with open(output_file, "a") as f:
                                f.write(json.dumps(record) + "\n")
                            # Skip the rest of this sample and continue with the next one.
                            continue
                        # Not an OOM: re-raise to be handled by the outer except
                        raise

                    # Count generated tokens and input tokens
                    in_seqs = inputs["input_ids"]
                    gen_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(in_seqs, generated_ids)]
                    gen_tokens = int(gen_trimmed[0].shape[-1]) if gen_trimmed else int(generated_ids.shape[-1])
                    text_input_tokens = int(in_seqs.shape[-1])
                    text_input_chars = len(text)

                    # Decode
                    response_list = processor.batch_decode(gen_trimmed, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)
                    response = response_list[0] if response_list else ""

                    # Memory after
                    if use_cuda:
                        mem_after_gpu = torch.cuda.max_memory_allocated(device)
                        mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
                        gpu_mem_mb = (mem_after_gpu) / (1024**2)
                        cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024**2)
                    else:
                        gpu_mem_mb = None
                        mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
                        cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024**2)

                    # Success logic:
                    # 1) The model outputs coords in the processor-resized space (model_width/height).
                    # 2) Transform GT bbox from ORIGINAL -> MODEL space and evaluate there.
                    ext = extract_coord(response)
                    if not ext["found"]:
                        raise RuntimeError("No coordinate parsed from model output.")

                    # Map ORIGINAL -> MODEL space
                    sx_gt = model_width  / float(orig_w)
                    sy_gt = model_height / float(orig_h)
                    mx1 = max(0, min(int(round(x1 * sx_gt)), model_width  - 1))
                    my1 = max(0, min(int(round(y1 * sy_gt)), model_height - 1))
                    mx2 = max(0, min(int(round(x2 * sx_gt)), model_width  - 1))
                    my2 = max(0, min(int(round(y2 * sy_gt)), model_height - 1))
                    gt_xyxy_model = [mx1, my1, mx2, my2]

                    pred_x, pred_y = ext["values"]
                    # Prediction is already in MODEL space; just clamp to MODEL frame.
                    pred_mx, pred_my = clamp_to_image(pred_x, pred_y, model_width, model_height)

                    success = point_in_bbox_xyxy(pred_mx, pred_my, gt_xyxy_model)

                    # Center + distance in MODEL space
                    gt_cx_m = (gt_xyxy_model[0] + gt_xyxy_model[2]) / 2.0
                    gt_cy_m = (gt_xyxy_model[1] + gt_xyxy_model[3]) / 2.0
                    dist_px = ((pred_mx - gt_cx_m) ** 2 + (pred_my - gt_cy_m) ** 2) ** 0.5

                    # Also provide an origin-space projection for downstream consumers that expect it.
                    scale_x_model_to_orig = orig_w / float(model_width)
                    scale_y_model_to_orig = orig_h / float(model_height)
                    pred_px_orig = pred_mx * scale_x_model_to_orig
                    pred_py_orig = pred_my * scale_y_model_to_orig
                    pred_px_orig, pred_py_orig = clamp_to_image(pred_px_orig, pred_py_orig, orig_w, orig_h)

                    if success:
                        correct += 1
                    else:
                        errors += 1

                    latency = t1 - t0
                    tps = (gen_tokens / latency) if latency > 0 else 0.0
                    latencies.append(latency)
                    if gpu_mem_mb is not None:
                        mems_gpu.append(gpu_mem_mb)
                    mems_cpu.append(cpu_mem_mb)

                    # Write per-sample JSONL
                    record = {
                        "image_id": item_id,
                        "instruction": task_prompt,
                        "raw_model_input_text": text,
                        "raw_model_input_image_path": resized_path,
                        "original_image_size": [orig_w, orig_h],
                        "resized_image_size": [model_width, model_height],
                        "raw_model_output": response,
                        "pred_result": success,
                        "pred_point_model_pixels": [pred_mx, pred_my],
                        "pred_point_orig_pixels": [pred_px_orig, pred_py_orig],
                        "pred_point_scale_used": [orig_w / float(model_width), orig_h / float(model_height)],
                        "gt_bbox_xyxy_original": gt_xyxy_original,
                        "gt_bbox_xyxy_model": gt_xyxy_model,
                        "gt_center_model": [gt_cx_m, gt_cy_m],
                        "dist_to_gt_center_pixels": dist_px,
                        "text_input_tokens": text_input_tokens,
                        "text_input_chars": text_input_chars,
                        "generated_tokens": gen_tokens,
                        "latency_s": latency,
                        "tokens_per_s": tps,
                        "gpu_mem_MB": gpu_mem_mb,
                        "cpu_mem_MB": cpu_mem_mb,
                        "was_resized": was_resized,
                        "original_mpx_bucket": orig_bucket,
                        "resized_mpx_bucket": resized_mpx_bucket,
                        "dataset_name": args.dataset_name,
                    }
                    with open(output_file, "a") as f:
                        f.write(json.dumps(record) + "\n")

                    per_sample.append(SampleMetrics(
                        image_id=item_id,
                        instruction=task_prompt,
                        original_image_size=(orig_w, orig_h),
                        resized_image_size=(model_width, model_height),
                        text_input_tokens=text_input_tokens,
                        text_input_chars=text_input_chars,
                        generated_tokens=gen_tokens,
                        latency_s=latency,
                        tokens_per_s=tps,
                        gpu_mem_MB=gpu_mem_mb,
                        cpu_mem_MB=cpu_mem_mb,
                        success=success,
                        gt_bbox_xyxy_original=gt_xyxy_original,
                        gt_bbox_xyxy_model=gt_xyxy_model,
                        dist_to_gt_center_pixels=dist_px,
                        raw_model_output=response,
                        raw_model_input_text=text,
                        raw_model_input_image_path=resized_path,
                        was_resized=was_resized,
                        original_mpx_bucket=orig_bucket,
                        resized_mpx_bucket=resized_mpx_bucket,
                        dataset_name=args.dataset_name,
                    ))

                except Exception as e:
                    # If any non-generate step OOMs, still try to recover and mark the sample.
                    if _is_oom_error(e):
                        logger.warning(f"OOM on {item_id} at {resized_mpx_bucket}mpx: {e}")
                        _recover_after_oom(use_cuda)
                        errors += 1
                        oom_samples += 1
                        # Best-effort minimal record. Some fields may not be available depending on where it failed.
                        record = {
                            "image_id": item_id,
                            "instruction": task_prompt if 'task_prompt' in locals() else "",
                            "raw_model_output": "<oom>",
                            "pred_result": False, 
                            "oom": True, 
                            "error_type": "oom",
                            "was_resized": was_resized if 'was_resized' in locals() else False,
                            "original_mpx_bucket": orig_bucket if 'orig_bucket' in locals() else 0,
                            "resized_mpx_bucket": resized_mpx_bucket if 'resized_mpx_bucket' in locals() else 0,
                            "dataset_name": args.dataset_name,
                        }
                        with open(output_file, "a") as f:
                            f.write(json.dumps(record) + "\n")
                    else:
                        logger.exception(f"Failure on {item_id} at {config['mpx_bucket']}mpx: {e}")
                        errors += 1
        
        except Exception as e:
            logger.exception(f"Error processing item: {e}")
            errors += 1
            pbar.update(1)  # Update progress even on error
    
    pbar.close()

    # Aggregate metrics
    total = len(per_sample)
    acc = (correct / total) if total > 0 else 0.0

    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p50_lat = percentile(latencies, 50)
    p95_lat = percentile(latencies, 95)

    avg_tps = (sum(m.tokens_per_s for m in per_sample) / len(per_sample)) if per_sample else 0.0
    avg_in_tokens = (sum(m.text_input_tokens for m in per_sample) / len(per_sample)) if per_sample else 0.0
    avg_gen_tokens = (sum(m.generated_tokens for m in per_sample) / len(per_sample)) if per_sample else 0.0

    avg_gpu_mb = (sum(mems_gpu) / len(mems_gpu)) if mems_gpu else None
    avg_cpu_mb = (sum(mems_cpu) / len(mems_cpu)) if mems_cpu else None

    # Calculate per-resolution accuracy
    resolution_stats = {}
    for bucket in mpx_buckets:
        bucket_samples = [s for s in per_sample if s.resized_mpx_bucket == bucket]
        if bucket_samples:
            bucket_correct = sum(1 for s in bucket_samples if s.success)
            resolution_stats[f"{bucket}mpx"] = {
                "samples": len(bucket_samples),
                "correct": bucket_correct,
                "accuracy": bucket_correct / len(bucket_samples),
                "avg_latency": sum(s.latency_s for s in bucket_samples) / len(bucket_samples),
            }

    summary = {
        "total_samples": total,
        "correct": correct,
        "errors": errors,
        "accuracy": acc,
        "latency_avg_s": avg_lat,
        "latency_p50_s": p50_lat,
        "latency_p95_s": p95_lat,
        "avg_tokens_per_s": avg_tps,
        "avg_text_input_tokens": avg_in_tokens,
        "avg_generated_tokens": avg_gen_tokens,
        "avg_gpu_mem_MB": avg_gpu_mb,
        "avg_cpu_mem_MB": avg_cpu_mb,
        "oom_samples": oom_samples,
        "resolution_stats": resolution_stats,
        "notes": {
            "mpx_buckets": mpx_buckets,
            "model_path": args.model_path,
            "test_name": args.test_name,
            "dataset_name": args.dataset_name,
        },
    }

    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {summary_file}")


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL")
    p.add_argument("--image_path", type=str, required=True, help="Folder containing images referenced by test_json")
    p.add_argument("--test_json", type=str, required=True, help="Path to dataset json")
    p.add_argument("--test_name", type=str, required=True, help="Used to name result files")
    p.add_argument("--output_dir", type=str, default=None, help="Directory for outputs (created if missing). Defaults to <model_path>/infer")
    p.add_argument("--seed", type=int, default=42, help="Random seed for selecting benchmark subset")
    p.add_argument("--think", action="store_true", help="Use the thinking variant of the question template")
    p.add_argument("--benchmark_size", type=int, default=None, help="Use first N samples for fair bench")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    
    # Dataset specification
    p.add_argument("--dataset_name", type=str, default="screenspot_pro",
                   choices=["screenspot", "screenspot_v2", "screenspot_pro"],
                   help="Specify which dataset format to use")
    
    # New argument for specifying megapixel buckets
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated list of megapixel resolutions to test (default: 1,2,4,6,8)")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run(args)