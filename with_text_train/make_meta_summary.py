#!/usr/bin/env python3
# make_meta_summary.py
# Crawl a RESULTS_ROOT produced by run_all_lookups.sh, collect accuracy metrics,
# and pick "best" runs (max acc, tiebreak by acc_delta_vs_baseline).

import argparse
import json
import os
import re
import csv
from datetime import datetime
from collections import defaultdict

DATASET_FOLDERS = {"ssv2", "ss_pro", "ss"}  # recognized dataset subdirs

SUMMARY_NAME_RE = re.compile(r"^selector_summary_(.+)\.json$")
TS_IN_TESTNAME_RE = re.compile(r"(\d{8}_\d{6})$")  # from timestamp() format

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_root", help="Root directory where evaluation summaries were written")
    ap.add_argument("--out-csv", default=None, help="Optional path for CSV (default: <results_root>/meta_summary.csv)")
    ap.add_argument("--out-json", default=None, help="Optional path for JSON (default: <results_root>/meta_summary.json)")
    return ap.parse_args()

def find_summaries(results_root):
    """Yield tuples (summary_path, rel_dir, filename)."""
    for dirpath, _, filenames in os.walk(results_root):
        for fn in filenames:
            if fn.startswith("selector_summary_") and fn.endswith(".json"):
                yield os.path.join(dirpath, fn), os.path.relpath(dirpath, results_root), fn

def split_layout(rel_dir):
    """
    Determine dataset and run_tag from a relative directory path under results_root.
    Handles both:
      NEW: <run_tag>/<dataset>/selector_run_<...>
      OLD: <dataset>/<run_tag>/selector_run_<...>
    Returns (run_tag, dataset). If dataset not found, returns (run_tag, "unknown").
    """
    parts = rel_dir.split(os.sep)

    # Try NEW layout: find the first segment that matches a known dataset
    for i, seg in enumerate(parts):
        if seg in DATASET_FOLDERS:
            run_tag = os.path.join(*parts[:i]) if i > 0 else ""
            dataset = seg
            return run_tag, dataset

    # Try OLD layout: first segment is dataset, remainder (up to selector_run_*) is run_tag
    if parts and parts[0] in DATASET_FOLDERS:
        dataset = parts[0]
        # run_tag is everything after dataset until we hit 'selector_run_*'
        rt_parts = []
        for seg in parts[1:]:
            if seg.startswith("selector_run_"):
                break
            rt_parts.append(seg)
        run_tag = os.path.join(*rt_parts) if rt_parts else ""
        return run_tag, dataset

    # Fallback: no dataset segment detected — treat everything as run_tag
    return rel_dir, "unknown"

def extract_testname(filename):
    m = SUMMARY_NAME_RE.match(filename)
    return m.group(1) if m else filename

def parse_timestamp_from_testname(test_name):
    """
    Returns a datetime from the trailing YYYYMMDD_HHMMSS if present; else None.
    """
    m = TS_IN_TESTNAME_RE.search(test_name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        return None

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def choose_best(rows):
    """
    Given iterable of dict rows with 'acc' and 'acc_delta', pick the best:
    - maximize acc
    - tiebreak by acc_delta (larger is better)
    """
    def key(r):
        return (r.get("acc", float("-inf")), r.get("acc_delta", float("-inf")))
    return max(rows, key=key)

def main():
    args = parse_args()
    results_root = os.path.abspath(args.results_root)
    out_csv = args.out_csv or os.path.join(results_root, "meta_summary.csv")
    out_json = args.out_json or os.path.join(results_root, "meta_summary.json")

    all_rows = []
    latest_by_key = {}  # (run_tag, dataset) -> row with latest ts

    for path, rel_dir, filename in find_summaries(results_root):
        run_tag, dataset = split_layout(rel_dir)
        test_name = extract_testname(filename)
        ts = parse_timestamp_from_testname(test_name)
        if ts is None:
            # fallback to file mtime if needed
            ts = datetime.fromtimestamp(os.path.getmtime(path))

        try:
            d = load_json(path)
        except Exception as e:
            # Skip unreadable/invalid files
            # print(f"WARNING: failed to read {path}: {e}")
            continue

        row = {
            "results_root": results_root,
            "summary_path": path,
            "run_tag": run_tag,                 # full architecture sweep path
            "dataset": dataset,                 # ssv2 / ss_pro / ss / unknown
            "test_name": test_name,
            "timestamp": ts.isoformat(),
            "n_items": d.get("n_items"),
            "acc": d.get("acc"),
            "acc_delta": d.get("acc_delta_vs_baseline"),
        }

        key = (run_tag, dataset)
        prev = latest_by_key.get(key)
        if prev is None or ts > datetime.fromisoformat(prev["timestamp"]):
            latest_by_key[key] = row

        all_rows.append(row)

    # De-dupe (keep only most recent per (run_tag, dataset))
    dedup_rows = list(latest_by_key.values())

    # Compute best selections
    # - overall best across all dedup rows
    best_overall = choose_best([r for r in dedup_rows if r.get("acc") is not None])

    # - best per dataset
    by_dataset = defaultdict(list)
    for r in dedup_rows:
        by_dataset[r["dataset"]].append(r)

    best_by_dataset = {}
    for ds, rows in by_dataset.items():
        valid = [r for r in rows if r.get("acc") is not None]
        if not valid:
            continue
        best_by_dataset[ds] = choose_best(valid)

    # Write CSV (dedup set; easiest to compare apples-to-apples)
    fieldnames = [
        "run_tag", "dataset", "test_name", "timestamp",
        "n_items", "acc", "acc_delta", "summary_path"
    ]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in sorted(dedup_rows, key=lambda x: (x["dataset"], x["run_tag"], x["timestamp"])):
            w.writerow({k: r.get(k) for k in fieldnames})

    # Write JSON bundle for programmatic consumption
    bundle = {
        "results_root": results_root,
        "rows_dedup": dedup_rows,
        "best_overall": best_overall,
        "best_by_dataset": best_by_dataset,
        "note": "Rows are deduplicated by (run_tag, dataset), keeping the most recent test_name timestamp.",
    }
    with open(out_json, "w") as f:
        json.dump(bundle, f, indent=2)

    # Friendly stdout summary
    print(f"Wrote CSV:  {out_csv}")
    print(f"Wrote JSON: {out_json}")
    print("\n== Best overall ==")
    print(f"- dataset: {best_overall['dataset']}")
    print(f"- run_tag: {best_overall['run_tag']}")
    print(f"- acc:     {best_overall['acc']:.6f}")
    print(f"- delta:   {best_overall['acc_delta']:+.6f}")
    print("\n== Best by dataset ==")
    for ds in sorted(best_by_dataset.keys()):
        r = best_by_dataset[ds]
        print(f"[{ds}] acc={r['acc']:.6f} delta={r['acc_delta']:+.6f} run_tag={r['run_tag']}")
