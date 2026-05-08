#!/usr/bin/env python3
import argparse, json, os, random, shutil, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import csv
from typing import Dict, Tuple, List

def read_pairs_file(pairs_path: Path):
    lines = [l.strip() for l in pairs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) % 2 != 0:
        raise ValueError("pairs-file must contain pairs of lines: jsonl then images_root.")
    pairs = [(Path(lines[i]), Path(lines[i+1])) for i in range(0, len(lines), 2)]
    return pairs

def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8"):
    """Write text atomically (to avoid partial files on crash)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)

def _atomic_copy(src: Path, dst: Path):
    """Atomic copy: copy to tmp then rename."""
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def subsample_jsonl(in_jsonl: Path, out_jsonl: Path, frac: float, rng: np.random.Generator):
    # read all non-empty lines
    with in_jsonl.open("r", encoding="utf-8") as f:
        lines = [ln for ln in (l.rstrip("\n") for l in f) if ln.strip()]
    if len(lines) == 0:
        raise ValueError(f"{in_jsonl} has 0 lines")

    if frac >= 0.999:  # keep all (avoid rewriting needlessly)
        if out_jsonl != in_jsonl:
            # If already exists, don't rewrite
            if not out_jsonl.exists():
                _atomic_copy(in_jsonl, out_jsonl)
        return len(lines)

    n_keep = max(1, int(round(len(lines) * frac)))
    idxs = np.arange(len(lines))
    rng.shuffle(idxs)
    keep = set(idxs[:n_keep].tolist())
    # Write atomically
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i, ln in enumerate(lines):
            if i in keep:
                f.write(ln + "\n")
    os.replace(tmp, out_jsonl)
    return n_keep

def make_reduced_pairs_file(base_pairs, work_dir: Path, frac: float, rng: np.random.Generator):
    """Create a new pairs.txt that points to (possibly) reduced JSONLs, preserving image roots."""
    reduced_pairs_path = work_dir / f"pairs_p{int(round(frac*100))}.txt"
    out_lines = []
    for jsonl_path, images_root in base_pairs:
        if frac >= 0.999:
            out_lines += [str(jsonl_path), str(images_root)]
        else:
            rel_dir = work_dir / f"jsonl_p{int(round(frac*100))}"
            rel_dir.mkdir(parents=True, exist_ok=True)
            out_jsonl = rel_dir / f"{jsonl_path.stem}.p{int(round(frac*100))}.jsonl"
            if not out_jsonl.exists():
                subsample_jsonl(jsonl_path, out_jsonl, frac, rng)
            out_lines += [str(out_jsonl), str(images_root)]
    _atomic_write_text(reduced_pairs_path, "\n".join(out_lines) + "\n", encoding="utf-8")
    return reduced_pairs_path

def run_train(script, pairs_file, out_dir, extra_args, cache_dir):
    cmd = [sys.executable, str(script), "--pairs-file", str(pairs_file), "--out-dir", str(out_dir)]
    if cache_dir:
        cmd += ["--cache-dir", str(cache_dir)]
    if extra_args:
        cmd += extra_args
    print(">> Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

def collect_metric(summary_path, key):
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            js = json.load(f)
        return float(js.get(key, np.nan))
    except Exception:
        return np.nan

def _read_existing_csv(csv_path: Path) -> Dict[float, Tuple[float, float]]:
    """Return mapping frac->(correct,best_bucket) for already saved rows."""
    if not csv_path.exists():
        return {}
    out: Dict[float, Tuple[float, float]] = {}
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                frac = float(row["fraction"])
                c = float(row["final_mean_val_correct_rate"])
                b = float(row["final_mean_val_best_bucket_rate"])
                out[frac] = (c, b)
    except Exception:
        # Corrupt CSV? Start fresh but keep file for forensics.
        return {}
    return out

def _append_csv_atomic(csv_path: Path, rows: List[Tuple[float, float, float]]):
    """Append rows to CSV atomically; create header if needed."""
    header = ["fraction", "final_mean_val_correct_rate", "final_mean_val_best_bucket_rate"]
    if not csv_path.exists():
        tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for frac, m1, m2 in rows:
                w.writerow([frac, m1, m2])
        os.replace(tmp, csv_path)
        return
    # Append
    tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    # Copy existing to tmp, then append
    shutil.copy2(csv_path, tmp)
    with tmp.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for frac, m1, m2 in rows:
            w.writerow([frac, m1, m2])
    os.replace(tmp, csv_path)

def _write_plot_atomic(plot_path: Path, results: List[Tuple[float, float, float]]):
    fr = [r[0]*100 for r in results]
    correct = [r[1] for r in results]
    best_bucket = [r[2] for r in results]

    plt.figure()
    plt.plot(fr, correct, marker="o", label="final_mean_val_correct_rate")
    plt.plot(fr, best_bucket, marker="o", label="final_mean_val_best_bucket_rate")
    plt.xlabel("Data used (%)")
    plt.ylabel("Metric")
    plt.title("Data Ablation Study")
    plt.grid(True)
    plt.legend()
    tmp = plot_path.parent / (plot_path.stem + "_tmp" + plot_path.suffix)
    plt.savefig(tmp, bbox_inches="tight")
    os.replace(tmp, plot_path)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-file", required=True, help="Path to original pairs.txt")
    ap.add_argument("--out-dir", required=True, help="Base output directory (wrapper will create p100,p80,...)")
    ap.add_argument("--train-script", default="train_v2.py", help="Path to train_v2.py")
    ap.add_argument("--fractions", default="1.0,0.8,0.6,0.4,0.2",
                    help="Comma-separated fractions, e.g. 1.0,0.8,0.6,0.4,0.2")
    ap.add_argument("--seed", type=int, default=42, help="Seed for ablation sampling")
    ap.add_argument("--cache-dir", default=None, help="Optional shared features cache dir (reused across runs)")
    ap.add_argument("--force", action="store_true",
                    help="Force re-run fractions even if summary.json exists")
    # Everything after '--' is passed straight through to train_v2.py (e.g., --num-queries 32 --pool logsumexp)
    ap.add_argument("extra", nargs=argparse.REMAINDER,
                    help="Extra args to forward to train_v2.py (prefix with --)")
    args = ap.parse_args()

    base_pairs = read_pairs_file(Path(args.pairs_file))
    out_base = Path(args.out_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    # Workspace for reduced files
    work_dir = out_base / "_ablation_workspace"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Fractions to run
    fracs = [float(x.strip()) for x in args.fractions.split(",") if x.strip()]
    # deterministic RNG
    rng = np.random.default_rng(args.seed)

    # Normalize passthrough args (drop leading '--' that argparse keeps in REMAINDER)
    extra_args = []
    if args.extra:
        extra_args = [x for x in args.extra if x != "--"]

    # Paths for final artifacts
    csv_path = out_base / "ablation_results.csv"
    plot_path = out_base / "ablation_plot.png"

    # Load any existing results (resume-friendly)
    existing = _read_existing_csv(csv_path)
    results = []
    # Seed results from existing CSV (so plot always reflects all finished runs)
    for frac, (m1, m2) in existing.items():
        results.append((frac, m1, m2))

    # Run all fractions (skipping completed unless --force)
    results = []
    for frac in fracs:
        tag = f"p{int(round(frac*100))}"
        out_dir = out_base / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        reduced_pairs = make_reduced_pairs_file(base_pairs, work_dir, frac, rng)
        summary = out_dir / "summary.json"

        if summary.exists() and not args.force:
            # Already finished; collect and continue
            m1 = collect_metric(summary, "final_mean_val_correct_rate")
            m2 = collect_metric(summary, "final_mean_val_best_bucket_rate")
            print(f"[resume] Skipping {tag}: summary.json exists. Metrics: correct={m1}, best_bucket={m2}")
            # Update in-memory results and ensure CSV/plot reflect it
            results = [r for r in results if r[0] != frac] + [(frac, m1, m2)]
            # Append (only if not already in CSV)
            if frac not in existing:
                _append_csv_atomic(csv_path, [(frac, m1, m2)])
                existing[frac] = (m1, m2)
            # Refresh plot each time (cheap and crash-safe)
            _write_plot_atomic(plot_path, sorted(results, key=lambda x: x[0], reverse=True))
            continue

        # Otherwise, (re)run training for this fraction
        run_train(args.train_script, reduced_pairs, out_dir, extra_args, args.cache_dir)

        m1 = collect_metric(summary, "final_mean_val_correct_rate")
        m2 = collect_metric(summary, "final_mean_val_best_bucket_rate")
        results = [r for r in results if r[0] != frac] + [(frac, m1, m2)]
        _append_csv_atomic(csv_path, [(frac, m1, m2)])
        existing[frac] = (m1, m2)
        _write_plot_atomic(plot_path, sorted(results, key=lambda x: x[0], reverse=True))

    # Final confirmation
    print(f"\nArtifacts ready:\n  {csv_path}\n  {plot_path}")

if __name__ == "__main__":
    main()
