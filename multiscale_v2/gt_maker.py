#!/usr/bin/env python3
import argparse, json, os, re
from collections import defaultdict

def _strip_resize_suffix(p: str) -> str:
    """
    Reverse temp resized filename patterns like: foo_1.0mpx.png -> foo.png
    If no pattern match, return original path.
    """
    if not p:
        return p
    root, ext = os.path.splitext(p)
    m = re.search(r"_(\d+(?:\.\d+)?)mpx$", root)
    if m:
        return root[: m.start()] + ext
    return p

def _safe_first(seq, default=None):
    for x in seq:
        if x is not None:
            return x
    return default

def _rel_for_ss_like(p: str) -> str:
    """
    SS / SS-PRO: prefer a path like '<topdir>/<filename>'.
    Heuristics:
      1) If it contains '/images/', return everything after that segment.
      2) Else, return '<parent>/<basename>' if possible.
    """
    if not p:
        return ""
    p = os.path.normpath(p)
    # Try to split on an 'images' folder boundary
    parts = p.split(os.sep)
    if "images" in parts:
        idx = parts.index("images")
        tail = parts[idx+1:]
        if tail:
            return os.path.join(*tail)
    # Fallback: parent/base
    parent = os.path.basename(os.path.dirname(p))
    base = os.path.basename(p)
    if parent and parent != os.sep and parent != "":
        return os.path.join(parent, base)
    return base

def _rel_for_ssv2(p: str) -> str:
    """
    SSV2: keep only the filename (no folder).
    """
    if not p:
        return ""
    return os.path.basename(os.path.normpath(p))

def _to_relative_path(p: str, variant: str) -> str:
    """
    Normalize to the desired relative path per variant.
    - ss / ss-pro: 'folder/filename.png'
    - ssv2: 'filename.png'
    Also strips any temporary resize suffix like *_1.0mpx.png.
    """
    if not p:
        return ""
    p = _strip_resize_suffix(p)
    if variant.lower() in ("ssv2", "ss-v2", "manual"):
        return _rel_for_ssv2(p)
    else:
        # default to ss/ss-pro behavior
        return _rel_for_ss_like(p)

def build_ground_truth(pred_jsonl_path: str, out_jsonl_path: str, variant: str):
    by_image = defaultdict(list)
    with open(pred_jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            image_id = rec.get("image_id")
            if image_id is None:
                continue
            by_image[image_id].append(rec)

    with open(out_jsonl_path, "w") as out:
        for image_id, runs in by_image.items():
            any_rec = runs[0]

            original_dim_bucket = any_rec.get("original_mpx_bucket", None)

            # original (W, H)
            orig_dims = _safe_first(
                (tuple(r.get("original_image_size", [])) for r in runs if r.get("original_image_size")),
                default=None
            )
            if orig_dims is None:
                orig_dims = _safe_first(
                    (tuple(r.get("resized_image_size", []))
                     for r in runs if not r.get("was_resized", True) and r.get("resized_image_size")),
                    default=(0, 0)
                )

            # Find "original run": not resized AND resized_mpx_bucket == original_mpx_bucket
            original_runs = [
                r for r in runs
                if (r.get("was_resized") is False) and (r.get("resized_mpx_bucket") == r.get("original_mpx_bucket"))
            ]
            original_run = original_runs[0] if original_runs else None

            def is_success(rec):
                if not rec:
                    return False
                if rec.get("oom"):
                    return False
                return bool(rec.get("pred_result", False))

            original_success = is_success(original_run)

            # resized successes
            resizing_success_buckets = sorted({
                r.get("resized_mpx_bucket")
                for r in runs
                if r.get("was_resized", False) and is_success(r) and (r.get("resized_mpx_bucket") is not None)
            })

            # Choose path (prefer original run path)
            if original_run and original_run.get("raw_model_input_image_path"):
                img_path = _to_relative_path(original_run["raw_model_input_image_path"], variant)
            else:
                any_path = _safe_first(
                    (r.get("raw_model_input_image_path") for r in runs if r.get("raw_model_input_image_path")),
                    default=None
                )
                img_path = _to_relative_path(any_path, variant) if any_path else ""

            # Apply your rules
            if (not original_success) and (len(resizing_success_buckets) == 0):
                # Case A: original fails AND no resizing successes
                correct_dim_buckets = []
                optimal_dim_bucket = original_dim_bucket
                is_hard = True
            elif len(resizing_success_buckets) > 0:
                # Case B: there are correct resizing runs (original may fail or succeed)
                correct_dim_buckets = resizing_success_buckets[:]  # already sorted asc
                optimal_dim_bucket = correct_dim_buckets[0]        # smallest correct bucket
                is_hard = False
            else:
                # Case C: original succeeds, all resizing runs fail
                correct_dim_buckets = [original_dim_bucket]
                optimal_dim_bucket = original_dim_bucket
                is_hard = False

            row = {
                "img_path": img_path,
                "original_dimensions": list(orig_dims),
                "original_dim_bucket": original_dim_bucket,
                "correct_dim_buckets": correct_dim_buckets,
                "optimal_dim_bucket": optimal_dim_bucket,
                "is_hard": is_hard,
            }
            out.write(json.dumps(row) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_jsonl", required=True, help="Path to prediction_results.jsonl")
    ap.add_argument("--out_jsonl", required=True, help="Where to write ground_truth.jsonl")
    ap.add_argument("--variant", required=True, choices=["ss", "ss-pro", "ssv2", "manual"],
                    help="Dataset variant to format paths for")
    args = ap.parse_args()
    build_ground_truth(args.pred_jsonl, args.out_jsonl, args.variant)

if __name__ == "__main__":
    main()
