# collate_runs.py
# -*- coding: utf-8 -*-
import argparse
import json
import math
from collections import defaultdict, OrderedDict
from typing import Dict, Any, List, Tuple

CANDIDATE_BUCKETS = [1.0, 2.0, 4.0, 6.0, 8.0]

def nearest_bucket(mpx: float) -> float:
    return min(CANDIDATE_BUCKETS, key=lambda b: abs(b - mpx))

def compute_mpx(size_wh: List[int]) -> float:
    if not size_wh or len(size_wh) != 2:
        return None
    w, h = size_wh
    return (float(w) * float(h)) / 1e6

def safe_get(d: Dict[str, Any], key: str, default=None):
    return d[key] if key in d else default

def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Best-effort: tolerate trailing commas or minor issues if needed
                try:
                    yield json.loads(line.rstrip(","))
                except Exception:
                    continue

def collate(input_jsonl: str, output_jsonl: str):
    # Organized by image_id
    grouped: Dict[str, Dict[str, Any]] = {}

    for rec in load_jsonl(input_jsonl):
        image_id = safe_get(rec, "image_id")
        if image_id is None:
            # Try to build image_id from path if missing
            raw_path = safe_get(rec, "raw_model_input_image_path")
            if raw_path:
                # Normalize path-like id
                image_id = raw_path.replace("\\", "/")
                image_id = image_id.split("/")[-2:]  # last two folders as fallback
                image_id = "/".join(image_id)
            else:
                # Skip if cannot identify
                continue

        entry = grouped.setdefault(image_id, {
            "image_id": image_id,
            "original_image_size": None,
            "original_mpx_bucket": None,
            "runs": defaultdict(list),  # bucket_str -> list of run dicts
            "buckets": OrderedDict()    # bucket_str -> aggregates
        })

        was_resized = bool(safe_get(rec, "was_resized", False))
        orig_size = safe_get(rec, "original_image_size")
        orig_bucket = safe_get(rec, "original_mpx_bucket")

        # Set original image size if present and was_resized == False
        if was_resized is False and orig_size:
            entry["original_image_size"] = orig_size
            if orig_bucket is not None:
                entry["original_mpx_bucket"] = float(orig_bucket)
            else:
                mpx = compute_mpx(orig_size)
                entry["original_mpx_bucket"] = nearest_bucket(mpx) if mpx else None

        # Determine bucket for this run
        bucket = safe_get(rec, "resized_mpx_bucket")
        if bucket is None:
            # Fall back to original_mpx_bucket or compute
            bucket = safe_get(rec, "original_mpx_bucket")
        if bucket is None:
            # Compute from resized_image_size or original_image_size
            resized_size = safe_get(rec, "resized_image_size")
            comp_size = resized_size or orig_size
            mpx = compute_mpx(comp_size) if comp_size else None
            bucket = nearest_bucket(mpx) if mpx is not None else None

        if bucket is None:
            # Cannot determine bucket—skip run
            continue

        bucket = float(bucket)
        if bucket not in CANDIDATE_BUCKETS:
            # Snap to nearest candidate to maintain consistency
            bucket = nearest_bucket(bucket)

        bucket_key = f"{bucket:.1f}"

        run = {
            "pred_result": bool(safe_get(rec, "pred_result", False)),
            "latency_s": float(safe_get(rec, "latency_s", float('nan'))),
            "resized_image_size": safe_get(rec, "resized_image_size"),
            "resized_mpx_bucket": bucket,
            "original_image_size": orig_size,  # duplicated here for completeness
        }
        entry["runs"][bucket_key].append(run)

        # If original size still unset, attempt to set it from any record
        if entry["original_image_size"] is None and orig_size:
            entry["original_image_size"] = orig_size
            if entry["original_mpx_bucket"] is None:
                mpx = compute_mpx(orig_size)
                entry["original_mpx_bucket"] = nearest_bucket(mpx) if mpx else None

    # Build aggregates
    with open(output_jsonl, "w", encoding="utf-8") as out:
        for image_id, data in grouped.items():
            buckets_aggr = OrderedDict()
            for b in CANDIDATE_BUCKETS:
                bkey = f"{b:.1f}"
                runs = data["runs"].get(bkey, [])
                if runs:
                    n = len(runs)
                    acc = sum(1.0 if r["pred_result"] else 0.0 for r in runs) / n
                    latencies = [r["latency_s"] for r in runs if isinstance(r["latency_s"], (int, float)) and not math.isnan(r["latency_s"])]
                    avg_latency = (sum(latencies) / len(latencies)) if latencies else None
                    buckets_aggr[bkey] = {
                        "n": n,
                        "acc": acc,
                        "avg_latency_s": avg_latency
                    }
                else:
                    buckets_aggr[bkey] = {
                        "n": 0,
                        "acc": None,
                        "avg_latency_s": None
                    }
            data["buckets"] = buckets_aggr

            # Convert defaultdict(list) to normal dict for serialization
            data["runs"] = {k: v for k, v in data["runs"].items()}

            out.write(json.dumps(data, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to the raw VLM run logs (JSONL).")
    ap.add_argument("--output", required=True, help="Path to write the collated per-image JSONL.")
    args = ap.parse_args()
    collate(args.input, args.output)

if __name__ == "__main__":
    main()