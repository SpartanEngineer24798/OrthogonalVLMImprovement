#!/usr/bin/env python3
# multi_res_benchmark_groundui.py
"""
GroundUI multi-resolution, batched benchmarking for Qwen2.5-VL.

Key features:
- Always batched inference (controlled by --batch_size).
- Optional balanced selection by native resolution (--balanced, --max_elements).
- Saves native resolution distribution (JSON + CSV).
- Robust output parsing for coordinates (<answer>...</answer>, HTML-escaped OK).
- In-memory resizing to target megapixels (no disk I/O for resized assets).
- Pre-filters missing/unreadable images to avoid batch crashes.
"""

import argparse
import csv
import html
import json
import logging
import math
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)
logger = logging.getLogger("groundui-bench")


# ----------------------------
# Low-level helpers
# ----------------------------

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


def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def get_mpx(width: int, height: int) -> float:
    return (width * height) / 1_000_000.0


def find_mpx_bucket(mpx: float, buckets: List[float], tolerance: float = 0.15) -> float:
    for b in buckets:
        if abs(mpx - b) / b <= tolerance:
            return b
    return min(buckets, key=lambda x: abs(x - mpx))


def point_in_bbox_xyxy(px: float, py: float, box: List[int]) -> bool:
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def clamp_to_frame(px: float, py: float, W: int, H: int) -> Tuple[int, int]:
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))


def resize_pil_to_mpx(img: Image.Image, target_mpx: float, tolerance: float = 0.10) -> Tuple[Image.Image, int, int, bool]:
    """
    Resize PIL image in memory to target megapixels. Keep aspect ratio.
    Returns (resized_img, new_w, new_h, was_resized).
    If within tolerance, returns a copy of the original (was_resized=False).
    """
    orig_w, orig_h = img.size
    current_mpx = get_mpx(orig_w, orig_h)
    if abs(current_mpx - target_mpx) / max(current_mpx, target_mpx) <= tolerance:
        return img.copy(), orig_w, orig_h, False

    target_pixels = target_mpx * 1_000_000.0
    current_pixels = orig_w * orig_h
    scale = math.sqrt(target_pixels / current_pixels)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resample = Image.BOX if scale < 1.0 else Image.BILINEAR
    resized = img.resize((new_w, new_h), resample=resample)
    return resized, new_w, new_h, True


def extract_coord(content: str) -> Dict[str, Any]:
    """
    Parse predicted (x, y) from model output.
    Handles HTML-escaped '<answer>...</answer>' and flexible formats.

    Returns: {"found": bool, "values": [x, y]}
    """
    txt = html.unescape(content or "")
    if "&lt;" in txt or "&gt;" in txt:
        txt = html.unescape(txt)

    # Prefer substring inside <answer>...</answer>
    m_ans = re.search(r'<\s*answer\s*>(.*?)<\s*/\s*answer\s*>', txt, flags=re.IGNORECASE | re.DOTALL)
    span = m_ans.group(1) if m_ans else txt

    # a) 'coordinate': [x, y] (quotes optional)
    m = re.search(
        r"(?:['\"]?coordinate['\"]?)\s*:\s*\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\]",
        span, flags=re.IGNORECASE | re.DOTALL
    )
    if m:
        return {"found": True, "values": [float(m.group(1)), float(m.group(2))]}

    # b) first bracketed pair [x, y]
    m = re.search(r'\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\]', span)
    if m:
        return {"found": True, "values": [float(m.group(1)), float(m.group(2))]}

    # c) first parenthesized pair (x, y)
    m = re.search(r'\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)', span)
    if m:
        return {"found": True, "values": [float(m.group(1)), float(m.group(2))]}

    return {"found": False, "values": [0.0, 0.0]}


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
    return float(d0 + d1)


# ----------------------------
# Qwen utils loader (for image packaging)
# ----------------------------

def _try_import_qwen_utils():
    from qwen_vl_utils import process_vision_info  # type: ignore
    return process_vision_info

process_vision_info = _try_import_qwen_utils()


# ----------------------------
# Dataset adapter (GroundUI)
# ----------------------------

class GroundUIAdapter:
    """
    Expected sample:
    {
      "image_path": "path/to/img.jpg",
      "instruction": "Click on ...",
      "bbox": [x1, y1, x2, y2],           # absolute XYXY (assumed)
      "resolution": [W, H],               # optional
      "source": "...", "platform": "..."
    }
    NOTE: if your data is absolute XYWH, set BBOX_FORMAT = "xywh".
    """
    BBOX_FORMAT = "xyxy"  # change to "xywh" if needed

    @staticmethod
    def load_dataset(path: str) -> List[dict]:
        _, ext = os.path.splitext(path.lower())
        if ext == ".jsonl":
            rows: List[dict] = []
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
            return rows
        with open(path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, list) else data.get("data", [])

    def get_image_path(self, item: dict, image_root: str) -> str:
        rel = (
            item.get("image_path")
            or item.get("img_filename")
        )
        if not rel:
            raise KeyError("Missing 'image_path' in item")
        return os.path.join(image_root, rel)

    def get_instruction(self, item: dict) -> str:
        return item.get("instruction", "")

    def get_item_id(self, item: dict) -> str:
        return item.get("image_path", "unknown")

    def get_item_resolution(self, item: dict, image_root: str) -> Optional[Tuple[int, int]]:
        # prefer metadata if present
        res = item.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    return (w, h)
            except Exception:
                pass
        try:
            path = self.get_image_path(item, image_root)
            with Image.open(path) as im:
                return im.size
        except Exception:
            return None

    def get_gt_bbox_xyxy(self, item: dict, orig_w: int, orig_h: int) -> List[int]:
        b = item.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            raise ValueError(f"Invalid bbox: {b}")
        if self.BBOX_FORMAT == "xyxy":
            x1, y1, x2, y2 = b
        elif self.BBOX_FORMAT == "xywh":
            x, y, w, h = b
            x1, y1, x2, y2 = x, y, x + w, y + h
        else:
            raise ValueError(f"Unsupported BBOX_FORMAT: {self.BBOX_FORMAT}")
        # clamp
        x1 = max(0, min(int(round(x1)), orig_w - 1))
        y1 = max(0, min(int(round(y1)), orig_h - 1))
        x2 = max(0, min(int(round(x2)), orig_w - 1))
        y2 = max(0, min(int(round(y2)), orig_h - 1))
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"Invalid bbox after clamp: {(x1, y1, x2, y2)}")
        return [x1, y1, x2, y2]


# ----------------------------
# Metrics
# ----------------------------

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
    gt_bbox_xyxy_original: List[int]
    gt_bbox_xyxy_model: List[int]
    dist_to_gt_center_pixels: float
    raw_model_output: str
    raw_model_input_text: str
    was_resized: bool
    original_mpx_bucket: float
    resized_mpx_bucket: float
    dataset_name: str


# ----------------------------
# Model
# ----------------------------

def load_model_and_processor(model_path: str):
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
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


# ----------------------------
# Balanced helpers
# ----------------------------

def filter_items_with_existing_images(
    data: List[dict],
    adapter: GroundUIAdapter,
    image_root: str,
    verify: bool = False,
) -> List[dict]:
    ok: List[dict] = []
    missing = 0
    bad = 0
    for it in data:
        try:
            p = adapter.get_image_path(it, image_root)
            if not os.path.isfile(p):
                missing += 1
                continue
            if verify:
                with Image.open(p) as img:
                    img.verify()
            ok.append(it)
        except Exception:
            bad += 1
    if missing or bad:
        logger.warning(f"Filtered out {missing} missing and {bad} unreadable images.")
    return ok


def build_resolution_distribution(
    data: List[dict], adapter: GroundUIAdapter, image_root: str
) -> Dict[Tuple[int, int], int]:
    counts: Dict[Tuple[int, int], int] = {}
    skipped = 0
    for item in tqdm(data, desc="Scanning native resolutions"):
        wh = adapter.get_item_resolution(item, image_root)
        if wh is None:
            skipped += 1
            continue
        counts[wh] = counts.get(wh, 0) + 1
    if skipped:
        logger.info(f"Skipped {skipped} items without resolvable resolution.")
    return counts


def save_resolution_distribution(
    counts: Dict[Tuple[int, int], int],
    total_items: int,
    out_json: str,
    out_csv: str,
):
    by_res = {
        f"{w}x{h}": {"count": c, "fraction": (c / total_items if total_items > 0 else 0.0)}
        for (w, h), c in counts.items()
    }
    top = sorted(((f"{w}x{h}", c) for (w, h), c in counts.items()), key=lambda x: (-x[1], x[0]))[:20]
    payload = {
        "total_items": total_items,
        "distinct_resolutions": len(counts),
        "by_resolution": by_res,
        "top20": top,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["width", "height", "count", "fraction"])
        for (w, h), c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            frac = c / total_items if total_items > 0 else 0.0
            writer.writerow([w, h, c, f"{frac:.6f}"])


def build_balanced_subset(
    data: List[dict],
    adapter: GroundUIAdapter,
    image_root: str,
    max_elements_per_resolution: int,
    seed: int,
) -> List[dict]:
    groups: Dict[Tuple[int, int], List[dict]] = {}
    for item in data:
        wh = adapter.get_item_resolution(item, image_root)
        if wh is None:
            continue
        groups.setdefault(wh, []).append(item)

    rng = random.Random(seed)
    selected: List[dict] = []
    for wh in sorted(groups.keys()):
        items = groups[wh]
        k = min(len(items), max_elements_per_resolution)
        picked = items if len(items) <= k else rng.sample(items, k)
        selected.extend(picked)

    rng.shuffle(selected)
    return selected


# ----------------------------
# Batched inference
# ----------------------------

def make_prompt(instruction: str) -> str:
    # No "think" variant; straightforward answer format
    return (
        f"In this UI screenshot, I want to perform the command '{instruction}'.\n"
        "Please provide the action to perform (enumerate in ['click'])"
        "and the coordinate where the cursor is moved to(integer) if click is performed.\n"
        "Output the final answer in <answer> </answer> tags directly."
        "The output answer format should be as follows:\n"
        "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
        "Please strictly follow the format."
    )


@dataclass
class Job:
    image_id: str
    instruction: str
    orig_w: int
    orig_h: int
    orig_bucket: float
    resized_mpx_bucket: float
    was_resized: bool
    gt_xyxy_original: List[int]
    # payload
    pil: Image.Image
    pil_w: int
    pil_h: int


def build_jobs_for_item(
    item: dict,
    adapter: GroundUIAdapter,
    image_root: str,
    mpx_buckets: List[float],
) -> List[Job]:
    image_path = adapter.get_image_path(item, image_root)
    instruction = adapter.get_instruction(item)
    image_id = adapter.get_item_id(item)
    if not instruction:
        return []

    with Image.open(image_path).convert("RGB") as im:
        orig_w, orig_h = im.size
        orig_mpx = get_mpx(orig_w, orig_h)
        orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
        gt_xyxy_original = adapter.get_gt_bbox_xyxy(item, orig_w, orig_h)

        jobs: List[Job] = []

        # Original resolution job
        pil0 = im.copy()
        jobs.append(Job(
            image_id=image_id,
            instruction=instruction,
            orig_w=orig_w, orig_h=orig_h,
            orig_bucket=orig_bucket,
            resized_mpx_bucket=orig_bucket,
            was_resized=False,
            gt_xyxy_original=gt_xyxy_original,
            pil=pil0, pil_w=orig_w, pil_h=orig_h
        ))

        # Other target buckets
        for bucket in mpx_buckets:
            if abs(orig_mpx - bucket) / max(orig_mpx, bucket) <= 0.10:
                continue
            pil_resized, new_w, new_h, was_resized = resize_pil_to_mpx(im, bucket, tolerance=0.10)
            jobs.append(Job(
                image_id=image_id,
                instruction=instruction,
                orig_w=orig_w, orig_h=orig_h,
                orig_bucket=orig_bucket,
                resized_mpx_bucket=bucket,
                was_resized=was_resized,
                gt_xyxy_original=gt_xyxy_original,
                pil=pil_resized, pil_w=new_w, pil_h=new_h
            ))
    return jobs


def flush_batch_and_generate(
    model,
    processor,
    device,
    jobs: List[Job],
    max_new_tokens: int,
    output_file: str,
    pbar: tqdm,
    stats_acc: Dict[str, Any],
):
    """
    Process a list of jobs as one batch. On OOM, splits recursively.
    """
    if not jobs:
        return

    def _process_slice(slice_jobs: List[Job]):
        # Build chat inputs (messages per sample) and texts
        messages_batch: List[List[Dict[str, Any]]] = []
        texts: List[str] = []
        for j in slice_jobs:
            query = '<image>\n' + make_prompt(j.instruction)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": j.pil},
                        {"type": "text", "text": query},
                    ],
                }
            ]
            messages_batch.append(messages)
            # Build chat template text aligned with images
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(text)

        # Package images/videos for batch
        image_inputs_batch, video_inputs_batch = process_vision_info(messages_batch)

        # Processor forward (batched)
        inputs = processor(
            text=texts,
            images=image_inputs_batch,
            videos=video_inputs_batch,
            padding=True,
            return_tensors="pt",
        )
        for k, v in list(inputs.items()):
            if torch.is_tensor(v):
                inputs[k] = v.to(device)

        # Determine per-sample model-space W,H
        grid_thw = inputs.get('image_grid_thw', None)
        if grid_thw is not None:
            patch_size = getattr(processor.image_processor, "patch_size", 14)
            model_sizes = [
                (int(grid_thw[i, 2].item() * patch_size), int(grid_thw[i, 1].item() * patch_size))
                for i in range(grid_thw.shape[0])
            ]  # (W, H)
        else:
            model_sizes = [(j.pil_w, j.pil_h) for j in slice_jobs]

        # Memory snapshot
        use_cuda = (device.type == "cuda")
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss

        # Generate
        t0 = time.perf_counter()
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

        # Token counts & decode
        in_ids = inputs["input_ids"]
        gen_trimmed = [out_ids[len(in_ids[i]):] for i, out_ids in enumerate(generated_ids)]
        gen_tokens_list = [int(t.shape[-1]) for t in gen_trimmed]
        text_input_tokens_list = [int(in_ids.shape[-1])] * len(slice_jobs)  # padded length (uniform)
        text_input_chars_list = [len(t) for t in texts]
        responses = processor.batch_decode(gen_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        # Memory after
        if use_cuda:
            mem_after_gpu = torch.cuda.max_memory_allocated(device)
            gpu_mem_mb = (mem_after_gpu) / (1024**2)
        else:
            gpu_mem_mb = None
        mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
        cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024**2)

        # Per-sample aggregation
        for idx, j in enumerate(slice_jobs):
            model_w, model_h = model_sizes[idx]
            response = responses[idx] if idx < len(responses) else ""
            gen_tokens = gen_tokens_list[idx] if idx < len(gen_tokens_list) else 0
            text_input_tokens = text_input_tokens_list[idx]
            text_input_chars = text_input_chars_list[idx]
            latency = (t1 - t0) / max(1, len(slice_jobs))
            tps = (gen_tokens / latency) if latency > 0 else 0.0

            # Map GT bbox to model space
            x1, y1, x2, y2 = j.gt_xyxy_original
            sx = model_w / float(j.orig_w)
            sy = model_h / float(j.orig_h)
            mx1 = max(0, min(int(round(x1 * sx)), model_w - 1)); my1 = max(0, min(int(round(y1 * sy)), model_h - 1))
            mx2 = max(0, min(int(round(x2 * sx)), model_w - 1)); my2 = max(0, min(int(round(y2 * sy)), model_h - 1))
            gt_xyxy_model = [mx1, my1, mx2, my2]

            ext = extract_coord(response)
            if not ext["found"]:
                success = False
                dist_px = 0.0
                pred_mx = pred_my = 0
                stats_acc["errors"] += 1
            else:
                pred_x, pred_y = ext["values"]
                pred_mx, pred_my = clamp_to_frame(pred_x, pred_y, model_w, model_h)
                success = point_in_bbox_xyxy(pred_mx, pred_my, gt_xyxy_model)
                cx = (gt_xyxy_model[0] + gt_xyxy_model[2]) / 2.0
                cy = (gt_xyxy_model[1] + gt_xyxy_model[3]) / 2.0
                dist_px = ((pred_mx - cx) ** 2 + (pred_my - cy) ** 2) ** 0.5
                if success:
                    stats_acc["correct"] += 1
                else:
                    stats_acc["errors"] += 1

            # Accumulate run-level stats
            stats_acc["latencies"].append(latency)
            if gpu_mem_mb is not None:
                stats_acc["mems_gpu"].append(gpu_mem_mb)
            stats_acc["mems_cpu"].append(cpu_mem_mb)

            # Write per-sample record
            record = {
                "image_id": j.image_id,
                "instruction": j.instruction,
                "raw_model_input_text": texts[idx],
                "original_image_size": [j.orig_w, j.orig_h],
                "resized_image_size": [model_w, model_h],
                "raw_model_output": response,
                "pred_result": success,
                "pred_point_model_pixels": [int(pred_mx), int(pred_my)],
                "pred_point_orig_pixels": [
                    int(pred_mx * (j.orig_w / float(model_w))),
                    int(pred_my * (j.orig_h / float(model_h))),
                ],
                "pred_point_scale_used": [j.orig_w / float(model_w), j.orig_h / float(model_h)],
                "gt_bbox_xyxy_original": j.gt_xyxy_original,
                "gt_bbox_xyxy_model": gt_xyxy_model,
                "gt_center_model": [(gt_xyxy_model[0] + gt_xyxy_model[2]) / 2.0, (gt_xyxy_model[1] + gt_xyxy_model[3]) / 2.0],
                "dist_to_gt_center_pixels": dist_px,
                "text_input_tokens": text_input_tokens,
                "text_input_chars": text_input_chars,
                "generated_tokens": gen_tokens,
                "latency_s": latency,
                "tokens_per_s": tps,
                "gpu_mem_MB": gpu_mem_mb,
                "cpu_mem_MB": cpu_mem_mb,
                "was_resized": j.was_resized,
                "original_mpx_bucket": j.orig_bucket,
                "resized_mpx_bucket": j.resized_mpx_bucket,
                "dataset_name": "groundui",
            }
            with open(output_file, "a") as f:
                f.write(json.dumps(record) + "\n")
            pbar.update(1)

    # Try full batch; on OOM, split recursively
    try:
        _process_slice(jobs)
    except Exception as e:
        if _is_oom_error(e):
            logger.warning(f"OOM on batch of size {len(jobs)}; splitting into halves.")
            _recover_after_oom(device.type == "cuda")
            if len(jobs) == 1:
                # emit minimal OOM record
                j = jobs[0]
                record = {
                    "image_id": j.image_id,
                    "instruction": j.instruction,
                    "original_image_size": [j.orig_w, j.orig_h],
                    "resized_image_size": [j.pil_w, j.pil_h],
                    "raw_model_output": "<oom>",
                    "pred_result": False,
                    "oom": True,
                    "error_type": "oom",
                    "text_input_tokens": 0,
                    "text_input_chars": 0,
                    "generated_tokens": 0,
                    "latency_s": 0.0,
                    "tokens_per_s": 0.0,
                    "gpu_mem_MB": None,
                    "cpu_mem_MB": None,
                    "was_resized": j.was_resized,
                    "original_mpx_bucket": j.orig_bucket,
                    "resized_mpx_bucket": j.resized_mpx_bucket,
                    "dataset_name": "groundui",
                }
                with open(output_file, "a") as f:
                    f.write(json.dumps(record) + "\n")
                stats_acc["errors"] += 1
                pbar.update(1)
            else:
                mid = len(jobs) // 2
                flush_batch_and_generate(model, processor, device, jobs[:mid], max_new_tokens, output_file, pbar, stats_acc)
                flush_batch_and_generate(model, processor, device, jobs[mid:], max_new_tokens, output_file, pbar, stats_acc)
        else:
            logger.exception("Batch failed with unexpected error.")
            raise
    finally:
        # Close PIL images (release file handles/memory)
        for j in jobs:
            try:
                j.pil.close()
            except Exception:
                pass


# ----------------------------
# Runner
# ----------------------------

def run(args):
    model, processor = load_model_and_processor(args.model_path)
    adapter = GroundUIAdapter()

    mpx_buckets = [float(x) for x in args.mpx_buckets.split(",")]

    out_dir = ensure_dir(args.output_dir if args.output_dir else os.path.join(args.model_path, "infer"))
    output_file = os.path.join(out_dir, f"prediction_results_{args.test_name}.jsonl")
    summary_file = os.path.join(out_dir, f"benchmark_summary_{args.test_name}.json")
    dist_json = os.path.join(out_dir, f"resolution_distribution_{args.test_name}.json")
    dist_csv = os.path.join(out_dir, f"resolution_distribution_{args.test_name}.csv")

    # Load all data
    all_data = adapter.load_dataset(args.test_json)
    if not all_data:
        logger.warning("Dataset is empty.")
        return

    # (Optional) Balanced: build and save distribution, then cap per resolution
    counts = build_resolution_distribution(all_data, adapter, args.image_root)
    save_resolution_distribution(counts, len(all_data), dist_json, dist_csv)
    logger.info(f"Saved resolution distribution to:\n  {dist_json}\n  {dist_csv}")
    if args.balanced:
        data_sel = build_balanced_subset(
            all_data, adapter=adapter, image_root=args.image_root,
            max_elements_per_resolution=args.max_elements, seed=args.seed
        )
        logger.info(f"[BALANCED] Selected {len(data_sel)} items (max {args.max_elements}/resolution).")
    else:
        data_sel = all_data
        logger.info(f"Selected {len(data_sel)} items (no balancing).")

    # Optional overall sampling after balancing
    if args.benchmark_size is not None and args.benchmark_size > 0:
        rng = random.Random(args.seed)
        n = min(args.benchmark_size, len(data_sel))
        data_sel = rng.sample(data_sel, n)
        logger.info(f"Sampled {len(data_sel)} items for benchmark (seed={args.seed}).")

    # Pre-filter missing/unreadable images
    data_sel = filter_items_with_existing_images(data_sel, adapter, args.image_root, verify=False)
    if not data_sel:
        logger.warning("No valid items after filtering.")
        return

    # Device
    device = next(model.parameters()).device
    use_cuda = (device.type == "cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    # Progress estimation: original + per-bucket (minus near-duplicates)
    total_jobs = 0
    for item in data_sel:
        try:
            p = adapter.get_image_path(item, args.image_root)
            with Image.open(p) as im:
                orig_w, orig_h = im.size
            orig_mpx = get_mpx(orig_w, orig_h)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
            test_count = 1 + sum(1 for b in mpx_buckets if abs(orig_mpx - b) / max(orig_mpx, b) > 0.10)
            total_jobs += test_count
        except Exception:
            total_jobs += 1 + len(mpx_buckets)

    pbar = tqdm(total=total_jobs, desc="GroundUI multi-resolution (batched)")

    # Run in batches
    batch_size = max(1, int(args.batch_size))
    pending: List[Job] = []

    # Accumulators for summary
    stats_acc = {
        "correct": 0,
        "errors": 0,
        "latencies": [],  # per-sample latency (batch latency / batch_size)
        "mems_gpu": [],
        "mems_cpu": [],
        "per_sample": [],  # not used; kept if extension later
        "oom_samples": 0
    }

    for item in data_sel:
        try:
            item_jobs = build_jobs_for_item(item, adapter, args.image_root, mpx_buckets)
            for j in item_jobs:
                pending.append(j)
                if len(pending) >= batch_size:
                    flush_batch_and_generate(
                        model, processor, device,
                        jobs=pending, max_new_tokens=args.max_new_tokens,
                        output_file=output_file, pbar=pbar, stats_acc=stats_acc
                    )
                    pending = []
        except Exception as e:
            logger.exception(f"Item failed to prepare: {e}")
            stats_acc["errors"] += 1

    # Final flush
    if pending:
        flush_batch_and_generate(
            model, processor, device,
            jobs=pending, max_new_tokens=args.max_new_tokens,
            output_file=output_file, pbar=pbar, stats_acc=stats_acc
        )

    pbar.close()

    # Aggregate summary
    total_samples = len(stats_acc["latencies"])
    correct = stats_acc["correct"]
    errors = stats_acc["errors"]
    acc = (correct / total_samples) if total_samples else 0.0
    avg_lat = sum(stats_acc["latencies"]) / len(stats_acc["latencies"]) if stats_acc["latencies"] else 0.0
    p50_lat = percentile(stats_acc["latencies"], 50)
    p95_lat = percentile(stats_acc["latencies"], 95)
    avg_tps = 0.0  # optional to compute precisely per-sample; omitted for cleanliness
    avg_gpu_mb = (sum(stats_acc["mems_gpu"]) / len(stats_acc["mems_gpu"])) if stats_acc["mems_gpu"] else None
    avg_cpu_mb = (sum(stats_acc["mems_cpu"]) / len(stats_acc["mems_cpu"])) if stats_acc["mems_cpu"] else None

    summary = {
        "total_samples": total_samples,
        "correct": correct,
        "errors": errors,
        "accuracy": acc,
        "latency_avg_s": avg_lat,
        "latency_p50_s": p50_lat,
        "latency_p95_s": p95_lat,
        "avg_tokens_per_s": avg_tps,
        "avg_gpu_mem_MB": avg_gpu_mb,
        "avg_cpu_mem_MB": avg_cpu_mb,
        "oom_samples": stats_acc["oom_samples"],
        "notes": {
            "mpx_buckets": mpx_buckets,
            "model_path": args.model_path,
            "test_name": args.test_name,
            "dataset_name": "groundui",
            "balanced": bool(args.balanced),
            "max_elements_per_resolution": args.max_elements if args.balanced else None,
            "batch_size": batch_size,
        },
    }
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {summary_file}")


# ----------------------------
# CLI
# ----------------------------

def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL")
    p.add_argument("--image_root", type=str, required=True, help="Folder containing the images referenced by test_json")
    p.add_argument("--test_json", type=str, required=True, help="Path to GroundUI dataset json/jsonl")
    p.add_argument("--test_name", type=str, required=True, help="Used to name result files")
    p.add_argument("--output_dir", type=str, default=None, help="Directory for outputs (default: <model_path>/infer)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--benchmark_size", type=int, default=None, help="Sample N rows after balancing/filtering")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated list of megapixel targets to test (e.g., '1,2,4')")
    p.add_argument("--balanced", action="store_true", help="Cap samples per native resolution")
    p.add_argument("--max_elements", type=int, default=1000, help="Max samples per native resolution when --balanced is set")
    p.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run(args)