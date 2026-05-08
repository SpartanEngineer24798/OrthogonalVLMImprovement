#!/usr/bin/env python3
import argparse
import json
import logging
import os
import re
import gc
import time
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
import psutil
from tqdm import tqdm

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# -----------------------
# Utilities (kept from original)
# -----------------------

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
                            im = Image.open(img).convert("RGB")
                            image_inputs.append(im)
            return image_inputs, None
        return _fallback

process_vision_info = _try_import_qwen_utils()

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def get_mpx(width: int, height: int) -> float:
    return (width * height) / 1_000_000

def find_mpx_bucket(mpx: float, buckets: List[float], tolerance: float = 0.15) -> float:
    for bucket in buckets:
        if abs(mpx - bucket) / bucket <= tolerance:
            return bucket
    return min(buckets, key=lambda x: abs(x - mpx))

def resize_to_mpx(image_path: str, out_dir: str, target_mpx: float,
                  tolerance: float = 0.1) -> Tuple[Optional[str], Tuple[int,int], Tuple[int,int], bool]:
    im = Image.open(image_path).convert("RGB")
    orig_w, orig_h = im.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Invalid image size")
    current_mpx = get_mpx(orig_w, orig_h)
    if abs(current_mpx - target_mpx) / max(current_mpx, target_mpx) <= tolerance:
        return None, (orig_w, orig_h), (orig_w, orig_h), False
    target_pixels = target_mpx * 1_000_000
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

def extract_coord(content: str):
    """
    Extract predicted (x, y) from the model output, preferring <answer>...</answer>.
    Supports either JSON-ish "coordinate": [x, y] or a fallback "(x, y)" match.
    """
    def parse_values_from_text(txt: str):
        m = re.search(r"""["']coordinate["']\s*:\s*\[([^\]]+)\]""", txt)
        if not m:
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

def clamp_to_image(px: float, py: float, W: int, H: int):
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))

def point_in_bbox_xyxy(px: float, py: float, box):
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)

def convert_ratio_xyxy_to_abs_xyxy(bbox_ratio: List[float], W: int, H: int) -> List[float]:
    x1, y1, x2, y2 = bbox_ratio
    return [x1 * W, y1 * H, x2 * W, y2 * H]

# -----------------------
# Dataset adapters
# -----------------------

class CustomClickDataset:
    """
    Generic adapter.

    Supports items shaped as:
      - Windows-style (original): {"image": <name>, "bbox": [x1,y1,x2,y2] (ratios 0..1), "content": <label>, "id": <opt>}
      - Mac-expanded items (see MacClickDataset.load): {"image": <name>, "bbox_abs": [x1,y1,x2,y2] (pixels), "content": <label>, "id": <opt>}
    """
    @staticmethod
    def load(path: str) -> List[dict]:
        _, ext = os.path.splitext(path.lower())
        if ext == ".jsonl":
            rows = []
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
            return rows
        with open(path, "r") as f:
            data = json.load(f)
            return data.get("samples", data)

    @staticmethod
    def image_path(item: dict, image_root: str) -> str:
        img = item.get("image")
        if not img:
            raise KeyError("Item missing 'image'")
        return os.path.join(image_root, img)

    @staticmethod
    def instruction(item: dict) -> str:
        c = item.get("content", "").strip()
        return c or "Click the target"

    @staticmethod
    def gt_bbox_xyxy(item: dict, W: int, H: int) -> List[float]:
        # Prefer absolute bbox if present
        if "bbox_abs" in item and isinstance(item["bbox_abs"], (list, tuple)) and len(item["bbox_abs"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in item["bbox_abs"]]
            return [x1, y1, x2, y2]
        # Fallback to ratio bbox
        bbox = item.get("bbox")
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            raise ValueError("bbox must be a length-4 list/tuple")
        return convert_ratio_xyxy_to_abs_xyxy(bbox, W, H)

    @staticmethod
    def item_id(item: dict) -> str:
        return item.get("id") or item.get("image") or "unknown"

class MacClickDataset:
    """
    Expands a Create ML-style JSONL into per-annotation items.
    Create ML coordinates are center-based pixels: (x_center, y_center, width, height).
    """
    @staticmethod
    def load(jsonl_path: str) -> List[dict]:
        out: List[dict] = []
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                img = row.get("image")
                anns = row.get("annotations", [])
                if not img or not isinstance(anns, list):
                    continue
                for idx, ann in enumerate(anns):
                    label = ann.get("label", "").strip()
                    coords = ann.get("coordinates", {})
                    x = float(coords.get("x", 0.0))
                    y = float(coords.get("y", 0.0))
                    w = float(coords.get("width", 0.0))
                    h = float(coords.get("height", 0.0))

                    x1 = x - w / 2.0
                    y1 = y - h / 2.0
                    x2 = x1 + w
                    y2 = y1 + h

                    item = {
                        "image": img,
                        "content": label or "Click the target",
                        "bbox_abs": [x1, y1, x2, y2],
                        "id": f"{img}::{idx}:{label}",
                    }
                    out.append(item)
        return out

# -----------------------
# Metrics dataclass
# -----------------------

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
    gt_bbox_xyxy_original: List[float]
    gt_bbox_xyxy_model: List[float]
    dist_to_gt_center_pixels: float
    raw_model_output: str
    raw_model_input_text: str
    raw_model_input_image_path: str
    was_resized: bool
    original_mpx_bucket: float
    resized_mpx_bucket: float
    dataset_name: str

# -----------------------
# Model load
# -----------------------

def load_model_and_processors(model_path: str) -> Tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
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

# -----------------------
# Core runner
# -----------------------

def run(args):
    model, processor = load_model_and_processors(args.model_path)
    adapter = CustomClickDataset

    # Parse mpx buckets
    mpx_buckets = [float(x) for x in args.mpx_buckets.split(",")]

    # Output dirs/files
    infer_dir = ensure_dir(args.output_dir or os.path.join(args.model_path, "infer"))
    output_file  = os.path.join(infer_dir, f"prediction_results_{args.test_name}.jsonl")
    summary_file = os.path.join(infer_dir, f"benchmark_summary_{args.test_name}.json")
    tmp_img_dir  = os.path.join(infer_dir, "_tmp_resized")
    ensure_dir(tmp_img_dir)

    # Load dataset
    if args.variation == "mac":
        all_data = MacClickDataset.load(args.test_json)
        dataset_name = "mac_click"
    else:
        all_data = adapter.load(args.test_json)
        dataset_name = "windows_click"

    # Subsample (fair/random)
    if args.benchmark_size is not None and args.benchmark_size > 0:
        n = min(args.benchmark_size, len(all_data))
        rng = random.Random(args.seed)
        data = rng.sample(all_data, n)
    else:
        data = all_data

    logger.info(f"Total selected samples: {len(data)}")
    if len(data) == 0:
        logger.warning("No samples to process.")
        return

    device = next(model.parameters()).device
    use_cuda = (device.type == "cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    per_sample: List[SampleMetrics] = []
    errors = correct = 0
    latencies: List[float] = []
    oom_samples = 0
    mems_gpu: List[float] = []
    mems_cpu: List[float] = []

    # Count iterations for progress bar
    total_iterations = 0
    for item in data:
        try:
            image_path = adapter.image_path(item, args.image_path)
            im = Image.open(image_path)
            orig_mpx = get_mpx(*im.size)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
            # original + all distinct buckets
            test_buckets = {orig_bucket, *mpx_buckets}
            total_iterations += len(test_buckets)
        except Exception:
            total_iterations += len(mpx_buckets) + 1

    pbar = tqdm(total=total_iterations, desc="Processing images at multiple resolutions")

    for item in data:
        try:
            image_path = adapter.image_path(item, args.image_path)
            instruction = adapter.instruction(item)
            item_id = adapter.item_id(item)

            if not instruction:
                logger.warning(f"Empty instruction for item {item_id}, skipping")
                continue

            im = Image.open(image_path)
            orig_w, orig_h = im.size
            orig_mpx = get_mpx(orig_w, orig_h)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)

            # Ground truth in ORIGINAL absolute xyxy
            gt_xyxy = adapter.gt_bbox_xyxy(item, orig_w, orig_h)
            x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
            if not (x2 > x1 and y2 > y1):
                logger.warning(f"Invalid bbox for {item_id}: {gt_xyxy}")
                continue
            x1 = max(0, min(int(round(x1)), orig_w - 1))
            y1 = max(0, min(int(round(y1)), orig_h - 1))
            x2 = max(0, min(int(round(x2)), orig_w - 1))
            y2 = max(0, min(int(round(y2)), orig_h - 1))
            gt_xyxy_original = [x1, y1, x2, y2]

            # What resolutions to test: original + any additional buckets far enough away
            test_configs = [{"target_mpx": orig_mpx, "mpx_bucket": orig_bucket, "is_original": True}]
            for bucket in mpx_buckets:
                if abs(orig_mpx - bucket) / max(orig_mpx, bucket) > 0.1:
                    test_configs.append({"target_mpx": bucket, "mpx_bucket": bucket, "is_original": False})

            for config in test_configs:
                pbar.update(1)

                if config["is_original"]:
                    resized_path = image_path
                    resized_w, resized_h = orig_w, orig_h
                    was_resized = False
                    resized_mpx_bucket = orig_bucket
                else:
                    resized_path_or_none, _, (resized_w, resized_h), was_resized = resize_to_mpx(
                        image_path, out_dir=tmp_img_dir, target_mpx=config["target_mpx"], tolerance=0.1
                    )
                    if resized_path_or_none is None:
                        # already close enough; skip duplicate
                        continue
                    resized_path = resized_path_or_none
                    resized_mpx_bucket = config["mpx_bucket"]

                question_template = (
                    f"In this UI screenshot, I want to perform the command 'click' on the element/task: {instruction}.\n"
                    "Please provide the action to perform (enumerate in ['click'])"
                    "and the coordinate where the cursor is moved to(integer) if click is performed.\n"
                    "Output the final answer in <answer> </answer> tags directly."
                    "The output answer format should be as follows:\n"
                    "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
                    "Please strictly follow the format."
                )
                query = question_template
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": resized_path},
                        {"type": "text", "text": query},
                    ],
                }]

                try:
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    image_inputs, video_inputs = process_vision_info(messages)

                    inputs = processor(
                        text=[text],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    )

                    # Move tensors to model device
                    model_device = device
                    for k, v in list(inputs.items()):
                        if torch.is_tensor(v):
                            inputs[k] = v.to(model_device)

                    grid_thw = inputs.get("image_grid_thw", None)
                    if grid_thw is not None:
                        grid_thw = grid_thw[0]
                        patch_size = getattr(processor.image_processor, "patch_size", 14)
                        model_height = int(grid_thw[1].item() * patch_size)
                        model_width  = int(grid_thw[2].item() * patch_size)
                    else:
                        model_width, model_height = resized_w, resized_h

                    # memory snapshot before
                    if use_cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss
                    else:
                        mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss

                    t0 = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            generated_ids = model.generate(
                                **inputs,
                                max_new_tokens=args.max_new_tokens,
                                do_sample=False,
                                temperature=1.0,
                                top_p=None,
                                top_k=None,
                                use_cache=True,
                            )
                        if use_cuda: torch.cuda.synchronize()
                        t1 = time.perf_counter()
                    except Exception as e:
                        if _is_oom_error(e):
                            logger.warning(f"OOM during generate() on {item_id} at {resized_mpx_bucket}mpx: {e}")
                            _recover_after_oom(use_cuda)
                            errors += 1
                            oom_samples += 1
                            record = {
                                "image_id": item_id,
                                "instruction": instruction,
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
                                "dataset_name": dataset_name,
                            }
                            with open(output_file, "a") as f:
                                f.write(json.dumps(record) + "\n")
                            continue
                        raise

                    in_seqs = inputs["input_ids"]
                    gen_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(in_seqs, generated_ids)]
                    gen_tokens = int(gen_trimmed[0].shape[-1]) if gen_trimmed else int(generated_ids.shape[-1])
                    text_input_tokens = int(in_seqs.shape[-1])
                    text_input_chars = len(text)

                    response_list = processor.batch_decode(gen_trimmed, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)
                    response = response_list[0] if response_list else ""

                    if use_cuda:
                        mem_after_gpu = torch.cuda.max_memory_allocated(device)
                        mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
                        gpu_mem_mb = (mem_after_gpu) / (1024**2)
                        cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024**2)
                    else:
                        gpu_mem_mb = None
                        mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
                        cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024**2)

                    ext = extract_coord(response)
                    if not ext["found"]:
                        raise RuntimeError("No coordinate parsed from model output.")

                    # Map ORIGINAL -> MODEL space (evaluate in model space)
                    sx_gt = model_width  / float(orig_w)
                    sy_gt = model_height / float(orig_h)
                    mx1 = max(0, min(int(round(x1 * sx_gt)), model_width  - 1))
                    my1 = max(0, min(int(round(y1 * sy_gt)), model_height - 1))
                    mx2 = max(0, min(int(round(x2 * sx_gt)), model_width  - 1))
                    my2 = max(0, min(int(round(y2 * sy_gt)), model_height - 1))
                    gt_xyxy_model = [mx1, my1, mx2, my2]

                    pred_x, pred_y = ext["values"]
                    pred_mx, pred_my = clamp_to_image(pred_x, pred_y, model_width, model_height)
                    success = point_in_bbox_xyxy(pred_mx, pred_my, gt_xyxy_model)

                    gt_cx_m = (gt_xyxy_model[0] + gt_xyxy_model[2]) / 2.0
                    gt_cy_m = (gt_xyxy_model[1] + gt_xyxy_model[3]) / 2.0
                    dist_px = ((pred_mx - gt_cx_m) ** 2 + (pred_my - gt_cy_m) ** 2) ** 0.5

                    # also provide origin-space projection
                    scale_x_model_to_orig = orig_w / float(model_width)
                    scale_y_model_to_orig = orig_h / float(model_height)
                    pred_px_orig = int(round(pred_mx * scale_x_model_to_orig))
                    pred_py_orig = int(round(pred_my * scale_y_model_to_orig))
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

                    record = {
                        "image_id": item_id,
                        "instruction": instruction,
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
                        "dataset_name": dataset_name,
                    }
                    with open(output_file, "a") as f:
                        f.write(json.dumps(record) + "\n")

                    per_sample.append(SampleMetrics(
                        image_id=item_id,
                        instruction=instruction,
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
                        dataset_name=dataset_name,
                    ))

                except Exception as e:
                    if _is_oom_error(e):
                        logger.warning(f"OOM on {item_id} at {resized_mpx_bucket}mpx: {e}")
                        _recover_after_oom(use_cuda)
                        errors += 1
                        oom_samples += 1
                        record = {
                            "image_id": item_id,
                            "instruction": instruction if 'instruction' in locals() else "",
                            "raw_model_output": "<oom>",
                            "pred_result": False,
                            "oom": True,
                            "error_type": "oom",
                            "was_resized": was_resized if 'was_resized' in locals() else False,
                            "original_mpx_bucket": orig_bucket if 'orig_bucket' in locals() else 0,
                            "resized_mpx_bucket": resized_mpx_bucket if 'resized_mpx_bucket' in locals() else 0,
                            "dataset_name": dataset_name,
                        }
                        with open(output_file, "a") as f:
                            f.write(json.dumps(record) + "\n")
                    else:
                        logger.exception(f"Failure on {item_id} at {config['mpx_bucket']}mpx: {e}")
                        errors += 1

        except Exception as e:
            logger.exception(f"Error processing item: {e}")
            errors += 1
            pbar.update(1)

    pbar.close()

    # Aggregate
    total = len(per_sample)
    acc = (correct / total) if total > 0 else 0.0

    def pctl(vs, p): return percentile(vs, p)
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p50_lat = pctl(latencies, 50) if latencies else 0.0
    p95_lat = pctl(latencies, 95) if latencies else 0.0

    avg_tps = (sum(m.tokens_per_s for m in per_sample) / len(per_sample)) if per_sample else 0.0
    avg_in_tokens = (sum(m.text_input_tokens for m in per_sample) / len(per_sample)) if per_sample else 0.0
    avg_gen_tokens = (sum(m.generated_tokens for m in per_sample) / len(per_sample)) if per_sample else 0.0

    avg_gpu_mb = (sum(mems_gpu) / len(mems_gpu)) if mems_gpu else None
    avg_cpu_mb = (sum(mems_cpu) / len(mems_cpu)) if mems_cpu else None

    resolution_stats: Dict[str, Dict[str, float]] = {}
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
            "dataset_name": dataset_name,
            "variation": args.variation,
        },
    }

    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {summary_file}")

def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL")
    p.add_argument("--image_path", type=str, required=True, help="Folder containing images")
    p.add_argument("--test_json", type=str, required=True, help="Path to dataset json/jsonl")
    p.add_argument("--test_name", type=str, required=True, help="Used to name result files")
    p.add_argument("--output_dir", type=str, default=None, help="Directory for outputs (defaults to <model_path>/infer)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for selecting subset")
    p.add_argument("--benchmark_size", type=int, default=None, help="Sample N items for fair bench")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated list of megapixel targets (default: 1,2,4,6,8)")

    # New args for dataset variation
    p.add_argument("--variation", type=str, choices=["windows", "mac"], default="windows",
                   help="Dataset variation: 'windows' (original) or 'mac'")

    return p

if __name__ == "__main__":
    args = build_argparser().parse_args()
    run(args)
