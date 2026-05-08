import argparse
import json
import logging
import os
import re
import gc
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

# -----------------------
# Helpers for OOM handling
# -----------------------

def _is_oom_error(e: Exception) -> bool:
    """
    Detect common OOM error strings from PyTorch/CUDA backends.
    """
    msg = str(e).lower()
    return (
        ("out of memory" in msg)
        or ("cuda error" in msg and "memory" in msg)
        or ("cublas status alloc failed" in msg)
    )

def _recover_after_oom(use_cuda: bool):
    """
    Best-effort memory cleanup so subsequent samples can run.
    """
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


# -----------------------
# Qwen VL vision util
# -----------------------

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


# -----------------------
# Dataset adapters
# -----------------------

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
        return bbox, "xyxy"  # ScreenSpot-Pro uses XYXY format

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
        """Override to handle the samples.json structure"""
        with open(path, "r") as f:
            data = json.load(f)
            return data.get("samples", [])

    def get_image_path(self, item: dict, image_dir: str) -> str:
        filepath = item["filepath"]
        if filepath.startswith("data/"):
            # two candidate resolutions
            candidate1 = os.path.join(image_dir, filepath[5:])   # assume image_dir == .../data
            candidate2 = os.path.join(image_dir, filepath)       # assume image_dir == parent of data
            if os.path.exists(candidate1):
                return candidate1
            if os.path.exists(candidate2):
                return candidate2
            return candidate1
        else:
            return os.path.join(image_dir, filepath)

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


# -----------------------
# Geometry / parsing utils
# -----------------------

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


def convert_bbox_format(
    bbox: List[float],
    from_format: str,
    to_format: str,
    img_width: int,
    img_height: int,
) -> List[float]:
    """Convert between different bbox formats."""
    if from_format == to_format:
        return bbox

    # First convert to absolute xyxy
    if from_format == "ratio_xyxy":
        x1, y1, x2, y2 = bbox
        abs_bbox = [x1 * img_width, y1 * img_height, x2 * img_width, y2 * img_height]
    elif from_format == "ratio_xywh":
        x, y, w, h = bbox
        abs_bbox = [
            x * img_width,
            y * img_height,
            (x + w) * img_width,
            (y + h) * img_height,
        ]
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
        return [
            x1 / img_width,
            y1 / img_height,
            (x2 - x1) / img_width,
            (y2 - y1) / img_height,
        ]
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


# -----------------------
# Model loading
# -----------------------

def load_model_and_processors(model_path: str) -> Tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    preferred_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    kwargs: Dict[str, Any] = dict(
        torch_dtype=preferred_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    try:
        kwargs["attn_implementation"] = "flash_attention_2"
    except Exception:
        pass

    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            **kwargs,
        )
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            **kwargs,
        )

    model.eval()
    return model, processor


# -----------------------
# Main run logic
# -----------------------

def run(args):
    model, processor = load_model_and_processors(args.model_path)
    adapter = get_dataset_adapter(args.dataset_name)

    if args.output_dir:
        infer_dir = ensure_dir(args.output_dir)
    else:
        infer_dir = ensure_dir(os.path.join(args.model_path, "infer"))
    ensure_dir(infer_dir)

    output_file = os.path.join(
        infer_dir,
        f"prediction_results_{args.test_name}.jsonl",
    )

    # Load dataset
    all_data = adapter.load_dataset(args.test_json)
    logger.info(f"Loaded {len(all_data)} items from {args.test_json}")

    # Optional subset
    if args.benchmark_size is not None and args.benchmark_size > 0:
        n = min(args.benchmark_size, len(all_data))
        rng = random.Random(args.seed)
        data = rng.sample(all_data, n)
        logger.info(f"Subsampled to {len(data)} items for benchmarking")
    else:
        data = all_data

    if not data:
        logger.warning("No data to process.")
        return

    device = next(model.parameters()).device
    use_cuda = device.type == "cuda"

    total_iterations = len(data) * args.num_trials
    pbar = tqdm(total=total_iterations, desc="Benchmarking VLM (no resizing)")

    with open(output_file, "w") as f_out:
        for item in data:
            try:
                image_path = adapter.get_image_path(item, args.image_path)
                instruction = adapter.get_instruction(item)
                gt_bbox_raw, bbox_format = adapter.get_ground_truth(item)
                item_id = adapter.get_item_id(item)

                if not instruction:
                    logger.warning(f"Empty instruction for {item_id}, skipping")
                    pbar.update(args.num_trials)
                    continue

                # Original image + bbox
                im = Image.open(image_path)
                orig_w, orig_h = im.size
                if orig_w <= 0 or orig_h <= 0:
                    logger.warning(f"Invalid image size for {item_id}, skipping")
                    pbar.update(args.num_trials)
                    continue

                gt_xyxy = convert_bbox_format(
                    gt_bbox_raw,
                    bbox_format,
                    "xyxy",
                    orig_w,
                    orig_h,
                )
                x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
                if not (x2 > x1 and y2 > y1):
                    logger.warning(f"Invalid bbox for {item_id}: {gt_xyxy}")
                    pbar.update(args.num_trials)
                    continue

                # Clamp bbox to original image
                x1 = max(0, min(int(round(x1)), orig_w - 1))
                y1 = max(0, min(int(round(y1)), orig_h - 1))
                x2 = max(0, min(int(round(x2)), orig_w - 1))
                y2 = max(0, min(int(round(y2)), orig_h - 1))
                gt_xyxy_original = [x1, y1, x2, y2]

                # Build prompt (same as your original logic, no resizing)
                question_template = (
                    f"In this UI screenshot, I want to perform the command '{instruction}'.\n"
                    "Please provide the action to perform (enumerate in ['click']) "
                    "and the coordinate where the cursor is moved to(integer) if click is performed.\n"
                    "Output the final answer in <answer> </answer> tags directly."
                    "The output answer format should be as follows:\n"
                    "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
                    "Please strictly follow the format."
                )

                random_tag = f"ID: {random.randint(100000, 999999)}"
                query = "<image>\n" + random_tag + "\n" + question_template

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_path},
                            {"type": "text", "text": query},
                        ],
                    }
                ]

                # Precompute text + image inputs once per item
                text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                image_inputs, video_inputs = process_vision_info(messages)
                base_inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )

                # Move to model device
                for k, v in list(base_inputs.items()):
                    if torch.is_tensor(v):
                        base_inputs[k] = v.to(device)

                # Read model-space image size, if available
                grid_thw = base_inputs.get("image_grid_thw", None)
                if grid_thw is not None:
                    grid_thw = grid_thw[0]
                    patch_size = getattr(
                        processor.image_processor,
                        "patch_size",
                        14,
                    )
                    model_height = int(grid_thw[1].item() * patch_size)
                    model_width = int(grid_thw[2].item() * patch_size)
                else:
                    model_width, model_height = orig_w, orig_h

                # Map GT bbox from ORIGINAL -> MODEL space (same for all trials)
                sx_gt = model_width / float(orig_w)
                sy_gt = model_height / float(orig_h)
                mx1 = max(0, min(int(round(x1 * sx_gt)), model_width - 1))
                my1 = max(0, min(int(round(y1 * sy_gt)), model_height - 1))
                mx2 = max(0, min(int(round(x2 * sx_gt)), model_width - 1))
                my2 = max(0, min(int(round(y2 * sy_gt)), model_height - 1))
                gt_xyxy_model = [mx1, my1, mx2, my2]

                # Multiple trials
                for trial_id in range(args.num_trials):
                    pbar.update(1)

                    # Clone inputs to avoid in-place surprises
                    inputs = {
                        k: (v.clone() if torch.is_tensor(v) else v)
                        for k, v in base_inputs.items()
                    }

                    try:
                        with torch.inference_mode():
                            generated_ids = model.generate(
                                **inputs,
                                max_new_tokens=args.max_new_tokens,
                                do_sample=True,
                                temperature=args.temperature,
                                top_p=args.top_p,
                                top_k=args.top_k,
                                use_cache=True,
                            )
                        # Strip input tokens
                        in_seqs = inputs["input_ids"]
                        gen_trimmed = [
                            out_ids[len(in_ids):]
                            for in_ids, out_ids in zip(in_seqs, generated_ids)
                        ]
                        response_list = processor.batch_decode(
                            gen_trimmed,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        response = response_list[0] if response_list else ""
                    except Exception as e:
                        if _is_oom_error(e):
                            logger.warning(
                                f"OOM during generate() on {item_id}, trial {trial_id}: {e}"
                            )
                            _recover_after_oom(use_cuda)
                            response = "<oom>"
                            success = False
                        else:
                            logger.exception(
                                f"Failure during generate() on {item_id}, trial {trial_id}: {e}"
                            )
                            response = "<error>"
                            success = False

                        # Even on error, write a record with pred_result=False
                        record = {
                            "image_id": item_id,
                            "instruction": instruction,
                            "raw_model_output": response,
                            "pred_result": success,
                            "bbox_original": gt_xyxy_original,
                            "trial_id": trial_id,
                        }
                        f_out.write(json.dumps(record) + "\n")
                        f_out.flush()
                        continue

                    # Parse prediction
                    ext = extract_coord(response)
                    if not ext["found"]:
                        success = False
                    else:
                        pred_x, pred_y = ext["values"]
                        pred_mx, pred_my = clamp_to_image(
                            pred_x,
                            pred_y,
                            model_width,
                            model_height,
                        )
                        success = point_in_bbox_xyxy(
                            pred_mx,
                            pred_my,
                            gt_xyxy_model,
                        )

                    # Write minimal record
                    record = {
                        "image_id": item_id,
                        "instruction": instruction,
                        "raw_model_output": response,
                        "pred_result": success,
                        "bbox_original": gt_xyxy_original,
                        "trial_id": trial_id,
                    }
                    f_out.write(json.dumps(record) + "\n")
                    f_out.flush()

            except Exception as e:
                logger.exception(f"Error processing item: {e}")
                pbar.update(args.num_trials)

    pbar.close()
    logger.info(f"Saved predictions to {output_file}")


# -----------------------
# CLI
# -----------------------

def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model_path",
        type=str,
        default="Qwen/Qwen2.5-VL",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help=(
            "Softmax temperature for sampling. "
            "Higher -> more random (default: 0.7)."
        ),
    )
    p.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling top-p (default: 0.9).",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=0,
        help="Top-k sampling (0 = disabled; default: 0).",
    )
    p.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Folder containing images referenced by test_json",
    )
    p.add_argument(
        "--test_json",
        type=str,
        required=True,
        help="Path to dataset json / jsonl",
    )
    p.add_argument(
        "--test_name",
        type=str,
        required=True,
        help="Used to name result files",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for outputs (created if missing). "
             "Defaults to <model_path>/infer",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for selecting benchmark subset",
    )
    p.add_argument(
        "--benchmark_size",
        type=int,
        default=None,
        help="If set, randomly sample N items from the dataset",
    )
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=1024,
    )
    p.add_argument(
        "--dataset_name",
        type=str,
        default="screenspot_pro",
        choices=["screenspot", "screenspot_v2", "screenspot_pro"],
        help="Specify which dataset format to use",
    )
    p.add_argument(
        "--num_trials",
        type=int,
        default=5,
        help="Number of repeated runs per sample",
    )
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run(args)
