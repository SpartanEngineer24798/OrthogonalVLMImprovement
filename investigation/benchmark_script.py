import argparse
import json
import logging
import pathlib
import os
import re
import gc
import time
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from PIL import ImageDraw
import torch
from qwen_vl_utils import process_vision_info
from PIL import Image
from tqdm import tqdm
from contextlib import suppress

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

def _is_oom_error(e: Exception) -> bool:
    msg = str(e).lower()
    return ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg) or ("cublas status alloc failed" in msg)

def _recover_after_oom(use_cuda: bool):
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        with suppress(Exception):
            torch.cuda.ipc_collect()
    gc.collect()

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
        return os.path.join(image_dir, item["img_filename"])
    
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
        return os.path.join(image_dir, item["filepath"])
    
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
        logger.warning(f"Unknown dataset '{dataset_name}', using default ScreenSpot adapter")
        return ScreenSpotAdapter()
    
    return adapters[dataset_name]()

def _safe_stub(s: str) -> str:
    s = os.path.basename(str(s))
    s = re.sub(r"[\\/\s]+", "_", s)
    s = re.sub(r"[^\w.\-]+", "_", s)
    return s

def extract_coord(content: str):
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


def convert_bbox_format(bbox: List[float], from_format: str, to_format: str, 
                        img_width: int, img_height: int) -> List[float]:
    if from_format == to_format:
        return bbox
    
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
    x1, y1, x2, y2 = box
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def clamp_to_image(px: float, py: float, W: int, H: int):
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))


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

@dataclass
class SampleMetrics:
    image_id: str
    instruction: str
    original_image_size: Tuple[int, int]
    resized_image_size: Tuple[int, int]
    original_mpx_bucket: float
    resized_mpx_bucket: float
    was_resized: bool
    latency_s: float
    gpu_mem_MB: Optional[float]
    gt_bbox_model: List[float]
    parsed_model_answer_model: List[int]
    gt_bbox_original: List[float]
    parsed_model_answer_original: List[int]
    success: bool
    dist_to_center_original: float
    dist_to_center_model: float

def load_model_and_processors(model_path: str) -> Tuple[Any, Any]:
    min_pixels = getattr(load_model_and_processors, "_min_pixels", 256 * 28 * 28)
    max_pixels = getattr(load_model_and_processors, "_max_pixels", 16000 * 28 * 28)

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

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

def _ceil_to_multiple(v: int, m: int) -> int:
    return ((v + m - 1) // m) * m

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
    load_model_and_processors._min_pixels = args.qwen_min_pixels
    load_model_and_processors._max_pixels = args.qwen_max_pixels
    model, processor = load_model_and_processors(args.model_path)

    adapter = get_dataset_adapter(args.dataset_name)
    
    mpx_buckets = [float(x) for x in args.mpx_buckets.split(',')]
    
    if args.output_dir:
        infer_dir = ensure_dir(args.output_dir)
    else:
        infer_dir = ensure_dir(os.path.join(args.model_path, 'infer'))
    ensure_dir(infer_dir)
    output_file = os.path.join(infer_dir, f'prediction_results_{args.dataset_name}.jsonl')
    summary_file = os.path.join(infer_dir, f'benchmark_summary_{args.dataset_name}.json')
    tmp_img_dir = os.path.join(infer_dir, "_tmp_resized")
    viz_dir = os.path.join(infer_dir, "_viz")
    ensure_dir(viz_dir)

    all_data = adapter.load_dataset(args.test_json)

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

    device = next(model.parameters()).device
    use_cuda = (device.type == "cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    per_sample: List[SampleMetrics] = []
    errors = 0
    correct = 0
    latencies = []
    oom_samples = 0
    mems_gpu = []

    total_iterations = 0
    for item in data:
        try:
            image_path = adapter.get_image_path(item, args.image_path)
            im = Image.open(image_path)
            orig_mpx = get_mpx(*im.size)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
            
            test_buckets = [orig_bucket]
            for bucket in mpx_buckets:
                if bucket not in test_buckets:
                    test_buckets.append(bucket)
            total_iterations += len(test_buckets)
        except Exception as e:
            logger.warning(f"Error calculating iterations for item: {e}")
            total_iterations += len(mpx_buckets)
    
    pbar = tqdm(total=total_iterations, desc="Processing images at multiple resolutions")
    
    for item in data:
        try:
            image_path = adapter.get_image_path(item, args.image_path)
            task_prompt = adapter.get_instruction(item)
            gt_bbox_raw, bbox_format = adapter.get_ground_truth(item)
            item_id = adapter.get_item_id(item)
            
            if not task_prompt:
                logger.warning(f"Empty instruction for item {item_id}, skipping")
                continue
            
            im = Image.open(image_path)
            orig_w, orig_h = im.size
            orig_mpx = get_mpx(orig_w, orig_h)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)
            
            gt_xyxy = convert_bbox_format(gt_bbox_raw, bbox_format, "xyxy", orig_w, orig_h)
            x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
            
            if not (x2 > x1 and y2 > y1):
                logger.warning(f"Invalid bbox for {item_id}: {gt_xyxy}")
                continue
                
            x1 = max(0, min(int(round(x1)), orig_w - 1))
            y1 = max(0, min(int(round(y1)), orig_h - 1))
            x2 = max(0, min(int(round(x2)), orig_w - 1))
            y2 = max(0, min(int(round(y2)), orig_h - 1))
            gt_xyxy_original = [x1, y1, x2, y2]
            gt_cx_o = (x1 + x2) / 2.0
            gt_cy_o = (y1 + y2) / 2.0

            test_configs = []
            
            test_configs.append({
                'target_mpx': orig_mpx,
                'mpx_bucket': orig_bucket,
                'is_original': True
            })
            
            for bucket in mpx_buckets:
                if abs(orig_mpx - bucket) / max(orig_mpx, bucket) > 0.1:
                    test_configs.append({
                        'target_mpx': bucket,
                        'mpx_bucket': bucket,
                        'is_original': False
                    })
            
            for config in test_configs:
                pbar.update(1)
                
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
                    
                    if resized_path_or_none is None:
                        continue
                        
                    resized_path = resized_path_or_none
                    resized_mpx_bucket = config['mpx_bucket']
                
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
                            {
                                "type": "image",
                                "image": resized_path,
                                "resized_width": _ceil_to_multiple(resized_w, 28),
                                "resized_height": _ceil_to_multiple(resized_h, 28),
                            },
                            {"type": "text", "text": query},
                        ],
                    }
                ]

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
                        model_width, model_height = resized_w, resized_h

                    if use_cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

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
                        if use_cuda:
                            torch.cuda.synchronize()
                        t1 = time.perf_counter()
                    except Exception as e:
                        if _is_oom_error(e):
                            logger.warning(f"OOM during generate() on {item_id} at {resized_mpx_bucket}mpx: {e}")
                            _recover_after_oom(use_cuda)
                            errors += 1
                            oom_samples += 1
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
                                "was_resized": was_resized,
                                "original_mpx_bucket": orig_bucket,
                                "resized_mpx_bucket": resized_mpx_bucket,
                                "dataset_name": args.dataset_name,
                            }
                            with open(output_file, "a") as f:
                                f.write(json.dumps(record) + "\n")
                            continue
                        raise

                    in_seqs = inputs["input_ids"]
                    gen_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(in_seqs, generated_ids)]

                    response_list = processor.batch_decode(gen_trimmed, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)
                    response = response_list[0] if response_list else ""

                    if use_cuda:
                        mem_after_gpu = torch.cuda.max_memory_allocated(device)
                        gpu_mem_mb = (mem_after_gpu) / (1024**2)
                    else:
                        gpu_mem_mb = None

                    ext = extract_coord(response)
                    if not ext["found"]:
                        raise RuntimeError("No coordinate parsed from model output.")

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
                    dist_to_center_model = ((pred_mx - gt_cx_m) ** 2 + (pred_my - gt_cy_m) ** 2) ** 0.5

                    scale_x_model_to_orig = orig_w / float(model_width)
                    scale_y_model_to_orig = orig_h / float(model_height)
                    pred_px_orig = pred_mx * scale_x_model_to_orig
                    pred_py_orig = pred_my * scale_y_model_to_orig
                    pred_px_orig, pred_py_orig = clamp_to_image(pred_px_orig, pred_py_orig, orig_w, orig_h)
                    dist_to_center_original = ((pred_px_orig - gt_cx_o) ** 2 + (pred_py_orig - gt_cy_o) ** 2) ** 0.5

                    if success:
                        correct += 1
                    else:
                        errors += 1

                    latency = t1 - t0
                    latencies.append(latency)
                    if gpu_mem_mb is not None:
                        mems_gpu.append(gpu_mem_mb)

                    record = {
                        "image_id": item_id,
                        "instruction": task_prompt,
                        "original_image_size": [orig_w, orig_h],
                        "resized_image_size": [model_width, model_height],
                        "original_mpx_bucket": orig_bucket,
                        "resized_mpx_bucket": resized_mpx_bucket,
                        "was_resized": was_resized,
                        "latency_s": latency,
                        "gpu_mem_MB": gpu_mem_mb,
                        "gt_bbox_model": gt_xyxy_model,
                        "parsed_model_answer_model": [pred_mx, pred_my],
                        "gt_bbox_original": gt_xyxy_original,
                        "parsed_model_answer_original": [pred_px_orig, pred_py_orig],
                        "success": success,
                        "dist_to_center_original": dist_to_center_original,
                        "dist_to_center_model": dist_to_center_model,
                    }
                    with open(output_file, "a") as f:
                        f.write(json.dumps(record) + "\n")
                    safe_id = _safe_stub(item_id)
                    viz_name = f"{safe_id}__{resized_mpx_bucket}mpx__{'ok' if success else 'fail'}"
                    try:
                        _save_viz(
                            viz_dir, resized_path, model_width, model_height,
                            (pred_mx, pred_my), gt_xyxy_model, viz_name
                        )
                    except Exception as _viz_e:
                        logger.warning(f"Viz save failed for {viz_name}: {_viz_e}")

                    per_sample.append(SampleMetrics(
                        image_id=item_id,
                        instruction=task_prompt,
                        original_image_size=(orig_w, orig_h),
                        resized_image_size=(model_width, model_height),
                        original_mpx_bucket=orig_bucket,
                        resized_mpx_bucket=resized_mpx_bucket,
                        was_resized=was_resized,
                        latency_s=latency,
                        gpu_mem_MB=gpu_mem_mb,
                        gt_bbox_model=gt_xyxy_model,
                        parsed_model_answer_model=[pred_mx, pred_my],
                        gt_bbox_original=gt_xyxy_original,
                        parsed_model_answer_original=[pred_px_orig, pred_py_orig],
                        success=success,
                        dist_to_center_original=dist_to_center_original,
                        dist_to_center_model=dist_to_center_model,
                    ))

                except Exception as e:
                    if _is_oom_error(e):
                        logger.warning(f"OOM on {item_id} at {resized_mpx_bucket}mpx: {e}")
                        _recover_after_oom(use_cuda)
                        errors += 1
                        oom_samples += 1
                        record = {
                            "image_id": item_id,
                            "instruction": task_prompt if 'task_prompt' in locals() else "",
                            "original_image_size": [orig_w, orig_h] if 'orig_w' in locals() else [0, 0],
                            "resized_image_size": [model_width, model_height] if 'model_width' in locals() else [0, 0],
                            "original_mpx_bucket": orig_bucket if 'orig_bucket' in locals() else 0,
                            "resized_mpx_bucket": resized_mpx_bucket if 'resized_mpx_bucket' in locals() else 0,
                            "was_resized": was_resized if 'was_resized' in locals() else False,
                            "latency_s": 0.0,
                            "gpu_mem_MB": None,
                            "gt_bbox_model": [0,0,0,0],
                            "parsed_model_answer_model": [0,0],
                            "gt_bbox_original": [0,0,0,0],
                            "parsed_model_answer_original": [0,0],
                            "success": False,
                            "dist_to_center_original": 0.0,
                            "dist_to_center_model": 0.0,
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

    total = len(per_sample)
    acc = (correct / total) if total > 0 else 0.0

    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p50_lat = percentile(latencies, 50)
    p95_lat = percentile(latencies, 95)

    avg_gpu_mb = (sum(mems_gpu) / len(mems_gpu)) if mems_gpu else None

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
        "avg_gpu_mem_MB": avg_gpu_mb,
        "oom_samples": oom_samples,
        "resolution_stats": resolution_stats,
        "notes": {
            "mpx_buckets": mpx_buckets,
            "model_path": args.model_path,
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
    p.add_argument("--output_dir", type=str, default=None, help="Directory for outputs (created if missing). Defaults to <model_path>/infer")
    p.add_argument("--seed", type=int, default=42, help="Random seed for selecting benchmark subset")
    p.add_argument("--benchmark_size", type=int, default=None, help="Use first N samples for fair bench")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    
    p.add_argument("--dataset_name", type=str, default="screenspot_pro",
                   choices=["screenspot", "screenspot_v2", "screenspot_pro"],
                   help="Specify which dataset format to use")
    
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated list of megapixel resolutions to test (default: 1,2,4,6,8)")

    p.add_argument("--qwen_min_pixels", type=int, default=256*28*28,
                   help="Qwen processor min_pixels (default aligns with model card examples)")
    p.add_argument("--qwen_max_pixels", type=int, default=12000*28*28,
                   help="Qwen processor max_pixels; raise above your largest image to prevent downscale")

    return p


def _draw_x(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, color: Tuple[int,int,int], width: int = 4):
    half = size // 2
    draw.line((x - half, y - half, x + half, y + half), fill=color, width=width)
    draw.line((x - half, y + half, x + half, y - half), fill=color, width=width)

def _save_viz(viz_dir: str, base_image_path: str, model_w: int, model_h: int,
              pred_xy: Tuple[int,int], gt_xyxy_model: List[int], name_stub: str):
    ensure_dir(viz_dir)
    im = Image.open(base_image_path).convert("RGB")
    if im.size != (model_w, model_h):
        im = im.resize((model_w, model_h), resample=Image.BILINEAR)
    draw = ImageDraw.Draw(im)
    x1, y1, x2, y2 = gt_xyxy_model
    draw.rectangle((x1, y1, x2, y2), outline=(0,255,0), width=4)
    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
    _draw_x(draw, cx, cy, size=18, color=(0,255,0), width=5)
    _draw_x(draw, pred_xy[0], pred_xy[1], size=22, color=(255,0,0), width=6)
    out_path = os.path.join(viz_dir, f"{name_stub}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im.save(out_path)

if __name__ == "__main__":
    args = build_argparser().parse_args()
    run(args)