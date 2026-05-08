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
from typing import Any, List, Optional, Tuple, Dict
from collections import defaultdict

import torch
from PIL import Image
import psutil
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

# -------------------------
# Logging / CUDA fast-paths
# -------------------------
logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Maximize speed on H200/Hopper:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True  # OK for inference with varying shapes
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
torch.set_float32_matmul_precision("high")


# -------------------------
# OOM utilities
# -------------------------
def _is_oom_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(s in msg for s in [
        "out of memory",
        "cuda out of memory",
        "mps out of memory",
        "cublas status alloc failed",
    ]) or ("cuda error" in msg and "memory" in msg)

def _recover_after_oom():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


# -------------------------
# Qwen image helper (fallback)
# -------------------------
def _try_import_qwen_utils():
    try:
        from qwen_vl_utils import process_vision_info  # type: ignore
        return process_vision_info
    except Exception:
        def _fallback(messages: List[dict]):
            imgs = []
            for m in messages:
                for c in m.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "image":
                        path_or_img = c.get("image")
                        if isinstance(path_or_img, Image.Image):
                            imgs.append(path_or_img)
                        else:
                            with Image.open(path_or_img) as im:
                                imgs.append(im.convert("RGB").copy())
            return imgs, None
        return _fallback

process_vision_info = _try_import_qwen_utils()

# -------------------------
# Grounding JSONL adapter
# -------------------------
class GroundingJsonlAdapter:
    """
    Loads jsonl rows like:
      {
        "id": "element_grounding/....png:15",
        "image_path": "element_grounding/....png",
        "status": "ok" | "error",
        "error_reason": "...",              # optional
        "bbox": [x, y, w, h],               # floats/decimals
        "keyword_description": "short",
        "detailed_description": "long"
      }

    Rules:
      - Skip any line where status != "ok".
      - Keep the unique row 'id' (so we can disambiguate multiple elements per image).
      - Build prompt text from BOTH descriptions.
      - Convert bbox (xywh floats) -> xyxy floats; validation included.
      - Optionally cap number of datapoints per image via max_per_img.
    """
    def __init__(self, jsonl_path: str, images_dir: str, max_per_img: Optional[int] = None):
        self.jsonl_path = jsonl_path
        self.images_dir = images_dir
        self.max_per_img = max_per_img

    @staticmethod
    def _iter_rows(path: str):
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception as e:
                    logger.warning(f"Skipping malformed JSON line: {e}")
                    continue

    @staticmethod
    def _xywh_to_xyxy(b: List[float]) -> Optional[List[float]]:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            return None
        try:
            x, y, w, h = map(float, b)
        except Exception:
            return None
        # guard against NaNs/negatives/zero
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
            return None
        if w <= 0 or h <= 0:
            return None
        return [x, y, x + w, y + h]

    def load_all(self) -> List[dict]:
        items: List[dict] = []
        per_image_counts: Dict[str, int] = defaultdict(int)
        for row in self._iter_rows(self.jsonl_path):
            if row.get("status") != "ok":
                continue  # (a) skip error rows

            item_id = row.get("id")
            img_rel = row.get("image_path")
            bbox_xyxy = self._xywh_to_xyxy(row.get("bbox", []))

            if not item_id or not img_rel or bbox_xyxy is None:
                continue

            # Enforce per-image cap if requested
            if self.max_per_img is not None:
                if per_image_counts[img_rel] >= self.max_per_img:
                    continue

            # Build prompt with BOTH descriptions (c)
            kw = row.get("keyword_description", "") or ""
            dd = row.get("detailed_description", "") or ""
            merged_desc = kw.strip()
            if dd.strip():
                merged_desc = f"{merged_desc}\n\n{dd.strip()}" if merged_desc else dd.strip()

            items.append({
                "item_id": item_id,            # unique per element (b: keep this)
                "image_rel": img_rel,          # per-image path
                "prompt_text": merged_desc,    # (c) both descriptions
                "gt_xyxy": bbox_xyxy,          # keep as floats; rounding later
            })
            per_image_counts[img_rel] += 1

        if not items:
            raise FileNotFoundError(f"No valid items parsed from {self.jsonl_path}")
        logger.info(f"Loaded {len(items)} items from {self.jsonl_path}")
        # Log a small summary to make the cap visible in output logs
        unique_images = len(per_image_counts) if per_image_counts else len({it['image_rel'] for it in items})
        cap_msg = f" (capped to {self.max_per_img}/image)" if self.max_per_img is not None else ""
        logger.info(f"Loaded {len(items)} items from {self.jsonl_path} across {unique_images} images{cap_msg}")
        return items

    def img_abs_path(self, item: dict) -> str:
        return os.path.join(self.images_dir, item["image_rel"])


# -------------------------
# Core helpers
# -------------------------
def extract_coord(content: str):
    """
    Extract [x,y] from <answer>...</answer> or raw text with:
      'coordinate': [x, y]  OR  (x, y)  OR  [x, y]
    """
    def parse(txt: str):
        m = re.search(r"""["']coordinate["']\s*:\s*\[([^\]]+)\]""", txt)
        if not m:
            p = re.search(r'\(([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\)', txt)
            if p:
                return [float(p.group(1)), float(p.group(2))]
            p2 = re.search(r'\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\]', txt)
            if p2:
                return [float(p2.group(1)), float(p2.group(2))]
            return None
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
        if len(nums) >= 2:
            return [float(nums[0]), float(nums[1])]
        return None

    m = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
    vals = parse(m.group(1)) if m else parse(content)
    if not vals:
        return {"found": False, "values": [0.0, 0.0]}
    return {"found": True, "values": vals}

def clamp_to_image(px: float, py: float, W: int, H: int):
    return max(0, min(int(round(px)), W - 1)), max(0, min(int(round(py)), H - 1))

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def _safe_file_exists(p: str) -> bool:
    try:
        return os.path.isfile(p) and os.path.getsize(p) > 0
    except Exception:
        return False

def get_mpx(w: int, h: int) -> float:
    return (w * h) / 1_000_000

def find_mpx_bucket(mpx: float, buckets: List[float], tolerance: float = 0.15) -> float:
    for b in buckets:
        if abs(mpx - b) / b <= tolerance:
            return b
    return min(buckets, key=lambda x: abs(x - mpx))

def _model_aligned_size(w: int, h: int, patch: int) -> Tuple[int, int]:
    """
    Many VLMs (e.g., Qwen2-VL) internally pad/align the input image size to a multiple
    of a patch size (commonly 14). Older runs may have logged this *model-aligned* size
    in 'resized_image_size'. To keep resume/backfill working, compute the aligned size.
    """
    if patch <= 1:
        return (w, h)
    aw = int(math.ceil(w / float(patch)) * patch)
    ah = int(math.ceil(h / float(patch)) * patch)
    return aw, ah

def _candidate_resume_keys(image_id: str, w: int, h: int, patch: int) -> List[str]:
    # Accept either the input resize dims (new scheme) or the model-aligned dims (old scheme).
    keys = [f"{image_id}|{int(w)}x{int(h)}"]
    aw, ah = _model_aligned_size(w, h, patch)
    if (aw, ah) != (w, h):
        keys.append(f"{image_id}|{aw}x{ah}")
    return keys

def resize_to_mpx(image_path: str, out_dir: str, target_mpx: float,
                  tolerance: float = 0.1) -> Tuple[Optional[str], Tuple[int,int], Tuple[int,int], bool]:
    # Cache key includes abs path, file size, mtime, and target mpx to handle updates.
    root, _ = os.path.splitext(os.path.basename(image_path))
    cache_dir = ensure_dir(out_dir)
    out_path = os.path.join(cache_dir, f"{root}_{target_mpx}mpx.png")

    # If cached, return sizes quickly.
    if _safe_file_exists(out_path):
        with Image.open(image_path) as im0:
            ow, oh = im0.size
        with Image.open(out_path) as im1:
            nw, nh = im1.size
        return out_path, (ow, oh), (nw, nh), True

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        ow, oh = im.size
        cur = get_mpx(ow, oh)
        if abs(cur - target_mpx) / max(cur, target_mpx) <= tolerance:
            return None, (ow, oh), (ow, oh), False
        target_pixels = target_mpx * 1_000_000
        scale = math.sqrt(target_pixels / (ow * oh))
        nw = max(1, int(round(ow * scale)))
        nh = max(1, int(round(oh * scale)))
        resample = Image.LANCZOS if scale < 1.0 else Image.BILINEAR
        im = im.resize((nw, nh), resample=resample)
        im.save(out_path, format="PNG")
    return out_path, (ow, oh), (nw, nh), True

# -------------------------
# Data structures
# -------------------------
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
    dataset_name: str = "figma_jsonl"


# -------------------------
# Model loading
# -------------------------
def load_model_and_processors(model_path: str) -> Tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map={"": 0},          # single GPU
        trust_remote_code=True,
    )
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


# -------------------------
# Prompt builder
# -------------------------
def build_question_text(human_prompt_text: str) -> str:
    """
    Use the dataset's human prompt verbatim (cleaned), then append a crisp instruction
    to produce the model's required click format.
    """
    return (
        "In this UI screenshot, I want to perform a 'click' command on the element described below.\n"
        f"Description:\n{human_prompt_text}\n\n"
        "Please provide the action to perform (enumerate in ['click']) "
        "and the coordinate where the cursor is moved to (integer) if click is performed.\n"
        "Output the final answer in <answer> </answer> tags directly."
        "The output answer format should be as follows:\n"
        "<answer>[{'action': 'click', 'coordinate': [x, y]}]</answer>\n"
        "Please strictly follow the format.\n"
    )


# -------------------------
# Percentile
# -------------------------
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


# -------------------------
# Runner (batched, OOM-adaptive)
# -------------------------
def _load_completed_keys(output_file: str) -> set:
    """
    Read previous JSONL results and return keys of finished items.
    Key: "{image_id}|{resized_w}x{resized_h}"
    Accepts both the input resize size and the model-aligned size (back-compat).
    """
    done = set()
    if not os.path.isfile(output_file):
        return done
    try:
        with open(output_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    # Do not mark OOM rows as completed; allow retry.
                    if rec.get("oom") is True:
                        continue
                    img = rec.get("image_id")
                    input_sz = rec.get("resized_image_size")   # input resize dims (new scheme)
                    model_sz = rec.get("model_image_size")     # model-aligned dims (new scheme)
                    # New scheme writes both; accept either
                    if img and isinstance(input_sz, (list, tuple)) and len(input_sz) == 2:
                        done.add(f"{img}|{int(input_sz[0])}x{int(input_sz[1])}")
                    if img and isinstance(model_sz, (list, tuple)) and len(model_sz) == 2:
                        done.add(f"{img}|{int(model_sz[0])}x{int(model_sz[1])}")
                    # Back-compat: old runs wrote model-aligned dims into 'resized_image_size' only.
                    # The 'input_sz' clause above already covers this situation.
                except Exception:
                    continue
    except Exception:
        pass
    return done

def run(args):
    # Parse mpx buckets
    mpx_buckets = [float(x) for x in args.mpx_buckets.split(",")]

    # Required output dir
    infer_dir = ensure_dir(args.output_dir)
    output_file = os.path.join(infer_dir, f'prediction_results_{args.test_name}.jsonl')
    summary_file = os.path.join(infer_dir, f'benchmark_summary_{args.test_name}.json')
    tmp_img_dir = os.path.join(infer_dir, "_tmp_resized")
    patch_for_resume = max(1, int(args.patch_size_for_resume))

    # Load dataset
    adapter = GroundingJsonlAdapter(args.jsonl_path, args.images_dir, max_per_img=args.max_datapoints_per_img)
    all_data = adapter.load_all()

    # Subsample (random)
    if args.benchmark_size is not None and args.benchmark_size > 0:
        n = min(args.benchmark_size, len(all_data))
        rng = random.Random(args.seed)
        data = rng.sample(all_data, n)
    else:
        data = all_data

    logger.info(f"Selected {len(data)} samples.")

    completed = _load_completed_keys(output_file) if not args.no_resume else set()
    work_items = []
    precomputed_resizes = 0
    skipped_due_to_resume = 0
    for item in tqdm(data, desc="Preparing resized images"):
        try:
            img_path = adapter.img_abs_path(item)
            with Image.open(img_path) as im:
                ow, oh = im.size

            orig_mpx = get_mpx(ow, oh)
            orig_bucket = find_mpx_bucket(orig_mpx, mpx_buckets)

            # Original config
            wi_orig = {
                "item": item,
                "img_path": img_path,
                "task_prompt": item["prompt_text"],
                "orig_w": ow, "orig_h": oh,
                "gt_xyxy": item["gt_xyxy"],
                "is_original": True,
                "resized_path": img_path,
                "resized_w": ow, "resized_h": oh,
                "was_resized": False,
                "orig_bucket": orig_bucket,
                "resized_bucket": orig_bucket,
            }
            if args.no_resume:
                work_items.append(wi_orig)
            else:
                img_key = item['item_id']
                candidate_keys = _candidate_resume_keys(img_key, ow, oh, patch_for_resume)
                if any(k in completed for k in candidate_keys):
                    skipped_due_to_resume += 1
                else:
                    work_items.append(wi_orig)

            # Other buckets
            for b in mpx_buckets:
                if abs(orig_mpx - b) / max(orig_mpx, b) <= 0.1:
                    continue
                res = resize_to_mpx(img_path, tmp_img_dir, b, tolerance=0.1)
                resized_path_or_none, _, (rw, rh), was_resized = res
                if resized_path_or_none is None:
                    continue
                precomputed_resizes += 1 if was_resized else 0
                wi_res = {
                    "item": item,
                    "img_path": img_path,
                    "task_prompt": item["prompt_text"],
                    "orig_w": ow, "orig_h": oh,
                    "gt_xyxy": item["gt_xyxy"],
                    "is_original": False,
                    "resized_path": resized_path_or_none,
                    "resized_w": rw, "resized_h": rh,
                    "was_resized": was_resized,
                    "orig_bucket": orig_bucket,
                    "resized_bucket": b,
                }
                if args.no_resume:
                    work_items.append(wi_res)
                else:
                    img_key = item['item_id']
                    candidate_keys = _candidate_resume_keys(img_key, rw, rh, patch_for_resume)
                    if any(k in completed for k in candidate_keys):
                        skipped_due_to_resume += 1
                    else:
                        work_items.append(wi_res)
        except Exception as e:
            logger.exception(f"Preparation failed for {item.get('image_rel','unknown')}: {e}")

    total_iters = len(work_items)
    if total_iters == 0:
        logger.warning("No work items to process.")
        if args.precompute_resizes_only:
            logger.info("Precompute-only mode: nothing further to do.")
        return

    logger.info(f"Resume: skipping {skipped_due_to_resume} items found in prior results.")
    logger.info(f"Prepared {total_iters} evaluation runs (post-resume filtering).")
    logger.info(f"Precomputed/used cached resizes: {precomputed_resizes}")

    # Early exit if just filling the resize cache
    if args.precompute_resizes_only:
        logger.info("Exiting after precomputing resizes (--precompute_resizes_only).")
        return

    # Load model/processor AFTER heavy I/O
    model, processor = load_model_and_processors(args.model_path)

    # Metrics accumulators
    per_sample: List[SampleMetrics] = []
    errors = 0
    correct = 0
    latencies = []
    oom_samples = 0
    mems_gpu = []
    mems_cpu = []

    # Batched generation with adaptive batch size
    current_bs = args.max_batch_size
    i = 0
    pbar = tqdm(total=total_iters, desc="Evaluating")
    device = next(model.parameters()).device

    while i < total_iters:
        batch_items = work_items[i:i + current_bs]

        # Build conversations: list of per-sample single-turn chats
        chat_convs = []
        for wi in batch_items:
            question_text = build_question_text(wi["task_prompt"])
            chat_convs.append([
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": wi["resized_path"]},
                        {"type": "text", "text": question_text},
                    ],
                }
            ])

        try:
            # Serialize texts for each conversation
            texts = processor.apply_chat_template(chat_convs, tokenize=False, add_generation_prompt=True)

            # Collect images per sample using qwen utility (per conversation)
            image_inputs: List[Image.Image] = []
            for conv in chat_convs:
                imgs, vids = process_vision_info(conv)
                # assume one image per sample
                image_inputs.append(imgs[0])

            inputs = processor(
                text=texts,
                images=image_inputs,
                videos=None,
                padding=True,
                return_tensors="pt",
            )
            # Move to GPU non-blocking
            for k, v in list(inputs.items()):
                if torch.is_tensor(v):
                    inputs[k] = v.to(device, non_blocking=True)

            # Derive model W/H per sample
            B = inputs["input_ids"].shape[0]
            grid = inputs.get("image_grid_thw", None)
            if grid is not None:
                patch = getattr(processor.image_processor, "patch_size", 14)
                model_sizes = [(int(grid[b, 2].item() * patch), int(grid[b, 1].item() * patch)) for b in range(B)]
            else:
                model_sizes = [(wi["resized_w"], wi["resized_h"]) for wi in batch_items]

            # Memory baseline
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            mem_before_cpu = psutil.Process(os.getpid()).memory_info().rss

            # Generate
            t0 = time.perf_counter()
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            # Token accounting & decode
            in_ids = inputs["input_ids"]
            trimmed = []
            for b in range(B):
                trimmed.append(generated_ids[b, in_ids.shape[1]:])
            responses = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

            # Memory after
            gpu_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else None
            mem_after_cpu = psutil.Process(os.getpid()).memory_info().rss
            cpu_mem_mb = (mem_after_cpu - mem_before_cpu) / (1024**2)

            # Batch stats
            batch_latency = t1 - t0
            latencies.append(batch_latency)
            if gpu_mem_mb is not None:
                mems_gpu.append(gpu_mem_mb)
            mems_cpu.append(cpu_mem_mb)

            # Per-example postproc
            for idx, (wi, resp) in enumerate(zip(batch_items, responses)):
                mw, mh = model_sizes[idx]
                x1, y1, x2, y2 = [float(v) for v in wi["gt_xyxy"]]
                # Clamp GT in original space
                ox, oy = wi["orig_w"], wi["orig_h"]
                x1 = max(0, min(int(round(x1)), ox - 1))
                y1 = max(0, min(int(round(y1)), oy - 1))
                x2 = max(0, min(int(round(x2)), ox - 1))
                y2 = max(0, min(int(round(y2)), oy - 1))
                if not (x2 > x1 and y2 > y1):
                    errors += 1
                    continue

                # Scale GT to model space
                sx = mw / float(ox)
                sy = mh / float(oy)
                mx1 = max(0, min(int(round(x1 * sx)), mw - 1))
                my1 = max(0, min(int(round(y1 * sy)), mh - 1))
                mx2 = max(0, min(int(round(x2 * sx)), mw - 1))
                my2 = max(0, min(int(round(y2 * sy)), mh - 1))

                ext = extract_coord(resp)
                gen_tokens = int(trimmed[idx].shape[-1]) if trimmed[idx] is not None else 0
                if not ext["found"]:
                    errors += 1
                    rec = {
                        "image_id": wi["item"]["item_id"],
                        "source_image_path": wi["item"]["image_rel"],
                        "instruction": wi["task_prompt"],
                        "raw_model_input_text": texts[idx],
                        "raw_model_input_image_path": wi["resized_path"],
                        "original_image_size": [ox, oy],
                        "resized_image_size": [wi["resized_w"], wi["resized_h"]],
                        "model_image_size": [mw, mh],
                        "raw_model_output": resp,
                        "pred_result": False,
                        "text_input_tokens": int(in_ids.shape[-1]),
                        "text_input_chars": len(texts[idx]),
                        "generated_tokens": gen_tokens,
                        "latency_s": batch_latency,
                        "tokens_per_s": (gen_tokens / batch_latency) if batch_latency > 0 else 0.0,
                        "gpu_mem_MB": gpu_mem_mb,
                        "cpu_mem_MB": cpu_mem_mb,
                        "was_resized": wi["was_resized"],
                        "original_mpx_bucket": wi["orig_bucket"],
                        "resized_mpx_bucket": wi["resized_bucket"],
                        "gt_bbox_xyxy_original": [x1, y1, x2, y2],
                        "gt_bbox_xyxy_model": [mx1, my1, mx2, my2],
                        "gt_center_model": [ (mx1+mx2)/2.0, (my1+my2)/2.0 ],
                        "dist_to_gt_center_pixels": None,
                        "pred_point_model_pixels": None,
                        "pred_point_orig_pixels": None,
                        "pred_point_scale_used": [ox/float(mw), oy/float(mh)],
                        "dataset_name": "figma_jsonl",
                    }
                    with open(output_file, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    continue

                px, py = ext["values"]
                pmx, pmy = clamp_to_image(px, py, mw, mh)
                hit = (mx1 <= pmx <= mx2) and (my1 <= pmy <= my2)
                if hit: correct += 1
                else: errors += 1

                gcx, gcy = (mx1 + mx2) / 2.0, (my1 + my2) / 2.0
                dist_px = ((pmx - gcx) ** 2 + (pmy - gcy) ** 2) ** 0.5
                sx_m2o = ox / float(mw)
                sy_m2o = oy / float(mh)
                pox = int(round(pmx * sx_m2o))
                poy = int(round(pmy * sy_m2o))
                pox, poy = clamp_to_image(pox, poy, ox, oy)

                rec = {
                    "image_id": wi["item"]["item_id"],
                    "source_image_path": wi["item"]["image_rel"],
                    "instruction": wi["task_prompt"],
                    "raw_model_input_text": texts[idx],
                    "raw_model_input_image_path": wi["resized_path"],
                    "original_image_size": [ox, oy],
                    "resized_image_size": [wi["resized_w"], wi["resized_h"]],
                    "model_image_size": [mw, mh],
                    "raw_model_output": resp,
                    "pred_result": hit,
                    "pred_point_model_pixels": [pmx, pmy],
                    "pred_point_orig_pixels": [pox, poy],
                    "pred_point_scale_used": [ox/float(mw), oy/float(mh)],
                    "gt_bbox_xyxy_original": [x1, y1, x2, y2],
                    "gt_bbox_xyxy_model": [mx1, my1, mx2, my2],
                    "gt_center_model": [gcx, gcy],
                    "dist_to_gt_center_pixels": dist_px,
                    "text_input_tokens": int(in_ids.shape[-1]),
                    "text_input_chars": len(texts[idx]),
                    "generated_tokens": gen_tokens,
                    "latency_s": batch_latency,
                    "tokens_per_s": (gen_tokens / batch_latency) if batch_latency > 0 else 0.0,
                    "gpu_mem_MB": gpu_mem_mb,
                    "cpu_mem_MB": cpu_mem_mb,
                    "was_resized": wi["was_resized"],
                    "original_mpx_bucket": wi["orig_bucket"],
                    "resized_mpx_bucket": wi["resized_bucket"],
                    "dataset_name": "figma_jsonl",
                }
                with open(output_file, "a") as f:
                    f.write(json.dumps(rec) + "\n")

                per_sample.append(SampleMetrics(
                    image_id=wi["item"]["item_id"],
                    instruction=wi["task_prompt"],
                    original_image_size=(ox, oy),
                    resized_image_size=(mw, mh),
                    text_input_tokens=int(in_ids.shape[-1]),
                    text_input_chars=len(texts[idx]),
                    generated_tokens=gen_tokens,
                    latency_s=batch_latency,
                    tokens_per_s=(gen_tokens / batch_latency) if batch_latency > 0 else 0.0,
                    gpu_mem_MB=gpu_mem_mb,
                    cpu_mem_MB=cpu_mem_mb,
                    success=hit,
                    gt_bbox_xyxy_original=[x1, y1, x2, y2],
                    gt_bbox_xyxy_model=[mx1, my1, mx2, my2],
                    dist_to_gt_center_pixels=dist_px,
                    raw_model_output=resp,
                    raw_model_input_text=texts[idx],
                    raw_model_input_image_path=wi["resized_path"],
                    was_resized=wi["was_resized"],
                    original_mpx_bucket=wi["orig_bucket"],
                    resized_mpx_bucket=wi["resized_bucket"],
                ))

            # Success: advance
            i += len(batch_items)
            pbar.update(len(batch_items))

            # Optional: gentle autoscale upward
            if args.autoscale_batch and current_bs < args.max_batch_size:
                current_bs = min(args.max_batch_size, current_bs + args.autoscale_step)

        except Exception as e:
            if _is_oom_error(e):
                oom_samples += len(batch_items)
                logger.warning(f"OOM at batch size {current_bs}: {e}")
                _recover_after_oom()
                if current_bs > 1:
                    current_bs = max(1, current_bs // 2)
                    continue
                else:
                    # BS==1 still OOM -> skip one with minimal record
                    wi = batch_items[0]
                    rec = {
                        "image_id": wi["item"]["item_id"],
                        "source_image_path": wi["item"]["image_rel"],
                        "instruction": wi["task_prompt"],
                        "resized_image_size": [wi["resized_w"], wi["resized_h"]],
                        "model_image_size": None,
                        "raw_model_output": "<oom>",
                        "pred_result": False,
                        "oom": True,
                        "error_type": "oom",
                        "was_resized": wi["was_resized"],
                        "original_mpx_bucket": wi["orig_bucket"],
                        "resized_mpx_bucket": wi["resized_bucket"],
                        "dataset_name": "figma_jsonl",
                    }
                    with open(output_file, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    errors += 1
                    i += 1
                    pbar.update(1)
                    if args.autoscale_batch:
                        current_bs = 1
                continue
            else:
                logger.exception(f"Batch failed at index {i}: {e}")
                errors += len(batch_items)
                i += len(batch_items)
                pbar.update(len(batch_items))
                continue

    pbar.close()

    # Aggregate metrics
    total = len(per_sample)
    acc = (sum(1 for s in per_sample if s.success) / total) if total else 0.0
    avg_lat = sum(m.latency_s for m in per_sample) / total if total else 0.0
    p50_lat = percentile([m.latency_s for m in per_sample], 50)
    p95_lat = percentile([m.latency_s for m in per_sample], 95)
    avg_tps = (sum(m.tokens_per_s for m in per_sample) / total) if total else 0.0
    avg_in_tokens = (sum(m.text_input_tokens for m in per_sample) / total) if total else 0.0
    avg_gen_tokens = (sum(m.generated_tokens for m in per_sample) / total) if total else 0.0
    avg_gpu_mb = (sum(mems_gpu) / len(mems_gpu)) if mems_gpu else None
    avg_cpu_mb = (sum(mems_cpu) / len(mems_cpu)) if mems_cpu else None

    # Per-resolution accuracy
    resolution_stats: Dict[str, Dict[str, float]] = {}
    for b in mpx_buckets:
        subs = [s for s in per_sample if abs(s.resized_mpx_bucket - b) < 1e-6]
        if subs:
            c = sum(1 for s in subs if s.success)
            resolution_stats[f"{b}mpx"] = {
                "samples": len(subs),
                "correct": c,
                "accuracy": c / len(subs),
                "avg_latency": sum(s.latency_s for s in subs) / len(subs),
            }

    summary = {
        "total_samples": total,
        "correct": sum(1 for s in per_sample if s.success),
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
            "dataset_name": "figma_jsonl",
            "jsonl_path": args.jsonl_path,
            "images_dir": args.images_dir,
            "max_batch_size": args.max_batch_size,
        },
    }
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {summary_file}")
    logger.info(f"Wrote per-sample records to {output_file}")


# -------------------------
# CLI
# -------------------------
def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="/share_1/users/eddie/models/Qwen2.5-VL-3B-UI-R1-E")
    p.add_argument("--jsonl_path", type=str, required=True,
                   help="Path to the JSONL dataset file")
    p.add_argument("--images_dir", type=str, required=True,
                   help="Directory containing all images referenced by the JSONL")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Directory for outputs (required)")
    p.add_argument("--max-datapoints-per-img", dest="max_datapoints_per_img", type=int, default=10,
                   help="Limit how many datapoints/queries to take per source image. ")
    p.add_argument("--test_name", type=str, default="gt_figma",
                   help="Used to name result files")
    p.add_argument("--seed", type=int, default=42, help="Random seed for subset selection")
    p.add_argument("--benchmark_size", type=int, default=None,
                   help="Evaluate on a random subset of this size (optional)")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--mpx_buckets", type=str, default="1,2,4,6,8",
                   help="Comma-separated megapixel targets (default: 1,2,4,6,8)")
    p.add_argument("--max_batch_size", type=int, default=1,
                   help="Max images per batch. OOM will auto-reduce.")
    p.add_argument("--autoscale_batch", action="store_true",
                   help="After successful batches, gradually increase batch size up to max.")
    p.add_argument("--autoscale_step", type=int, default=1,
                   help="How much to increase batch size after a successful batch when --autoscale_batch is set.")
    p.add_argument("--no_resume", action="store_true",
                   help="Do not skip items that already have results in the JSONL.")
    p.add_argument("--precompute_resizes_only", action="store_true",
                   help="Only precompute and cache all resized images, then exit.")
    p.add_argument("--patch_size_for_resume", type=int, default=14,
                   help=("Patch size used to derive model-aligned sizes for backward-compatible resume. "
                         "Older JSONL runs stored model-aligned dims in 'resized_image_size'. "
                         "Set to 1 to disable alignment if your model does not pad/align."))
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run(args)
