#!/usr/bin/env python3
import argparse
import json
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

def load_records(path: str) -> Iterable[Dict[str, Any]]:
    """Load input as JSONL or a single JSON array."""
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":  # JSON array
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("Top-level JSON must be a list when using array mode.")
            for obj in data:
                if isinstance(obj, dict):
                    yield obj
        else:  # JSONL
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

def to_float_or_none(v):
    try:
        return float(v)
    except Exception:
        return None

def normalize_bucket(rec: Dict[str, Any]) -> float:
    """
    Best-effort to get the bucket for a run.
    Prefer resized_mpx_bucket; fall back to original_mpx_bucket.
    """
    rb = to_float_or_none(rec.get("resized_mpx_bucket"))
    if rb is not None:
        return rb
    ob = to_float_or_none(rec.get("original_mpx_bucket"))
    if ob is not None:
        return ob
    # As a very last resort, infer from resized/original dims (rare). Default to 1.0.
    return 1.0

def extract_original_dimensions(rec: Dict[str, Any]) -> Tuple[int, int]:
    dims = rec.get("original_image_size")
    if isinstance(dims, (list, tuple)) and len(dims) == 2:
        return int(dims[0]), int(dims[1])
    raise ValueError("original_image_size missing or malformed")

def extract_original_bucket(rec: Dict[str, Any]) -> float:
    ob = rec.get("original_mpx_bucket")
    if ob is None:
        return 1.0
    try:
        return float(ob)
    except Exception:
        return 1.0

def convert(groups: Dict[Tuple[str, str], List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Convert grouped records (by (image_id, instruction)) to datapoints."""
    # Deterministic ordering for IDs
    ordered_keys = sorted(groups.keys(), key=lambda k: (k[0], k[1]))
    out: List[Dict[str, Any]] = []

    counter = 0
    for (image_id, instruction) in ordered_keys:
        runs = groups[(image_id, instruction)]
        # Reference record for shared fields
        ref = runs[0]

        # img_path == image_id (no hashing)
        img_path = image_id

        # Dimensions and original bucket (take from the first; you can add consistency checks if desired)
        try:
            ow, oh = extract_original_dimensions(ref)
        except Exception:
            # try to find a run that has original_image_size
            found = None
            for r in runs:
                try:
                    found = extract_original_dimensions(r)
                    break
                except Exception:
                    continue
            if found is None:
                raise
            ow, oh = found

        original_dim_bucket = extract_original_bucket(ref)

        # Collect successful buckets
        working_buckets = set()
        for r in runs:
            bucket = normalize_bucket(r)
            if r.get("pred_result") is True:
                working_buckets.add(bucket)

        correct_dim_buckets = sorted(float(b) for b in working_buckets)

        # Optimal bucket rule
        if correct_dim_buckets:
            optimal_dim_bucket = correct_dim_buckets[0]  # smallest working bucket
            is_hard = False
        else:
            optimal_dim_bucket = original_dim_bucket
            is_hard = True

        # Labels are the raw instruction (copy-paste)
        original_label = instruction
        full_label = instruction

        # ID assignment (sequential, deterministic)
        dp_id = f"dp_{counter:09d}"
        counter += 1

        out.append({
            "img_path": img_path,
            "id": dp_id,
            "original_label": original_label,
            "full_label": full_label,
            "original_dimensions": [ow, oh],
            "original_dim_bucket": float(original_dim_bucket),
            "correct_dim_buckets": correct_dim_buckets,
            "optimal_dim_bucket": float(optimal_dim_bucket) if optimal_dim_bucket is not None else None,
            "is_hard": bool(is_hard),
        })

    return out

def main():
    ap = argparse.ArgumentParser(description="Convert action-log JSON to datapoint JSON.")
    ap.add_argument("input", help="Path to input JSONL or JSON array")
    ap.add_argument("-o", "--output", help="Path to output JSONL (default: stdout)")
    ap.add_argument("--array", action="store_true",
                    help="Write a single JSON array instead of JSONL")
    args = ap.parse_args()

    # Load and group by (image_id, instruction)
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in load_records(args.input):
        image_id = rec.get("image_id")
        instruction = rec.get("instruction")
        if not image_id or not instruction:
            # Skip incomplete records silently; you can log if desired
            continue
        groups[(str(image_id), str(instruction))].append(rec)

    datapoints = convert(groups)

    # Write output
    if args.output:
        out_f = open(args.output, "w", encoding="utf-8")
    else:
        out_f = sys.stdout

    try:
        if args.array:
            json.dump(datapoints, out_f, ensure_ascii=False)
            out_f.write("\n")
        else:
            for dp in datapoints:
                out_f.write(json.dumps(dp, ensure_ascii=False) + "\n")
    finally:
        if out_f is not sys.stdout:
            out_f.close()

if __name__ == "__main__":
    main()
