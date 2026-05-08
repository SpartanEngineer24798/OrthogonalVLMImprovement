#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Three-stage tuner that launches train_selector.py as subprocesses with K-fold CV.
Stage 1: broader search over architecture + LR/WD + ranking + tie-break + batch.
Stage 2: use ALL features for top architectures (accuracy-first with epsilon).
Stage 3: smarter search (explore + focus near best) on the top Stage-2 candidates.

Selection rule at each stage:
- Keep candidates within --accuracy_epsilon of best val_correct_rate_mean.
- Among them, prefer lower val_latency_over_min_correct_mean.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ----- Defaults and search spaces -------------------------------------------

DEF_STAGE1_TRIALS = 100
DEF_STAGE1_EPOCHS = 12
DEF_STAGE2_TOP_ARCHS = 3
DEF_STAGE2_EPOCHS = 12
DEF_STAGE3_TOP_CANDIDATES = 5
DEF_STAGE3_TRIALS = 60
DEF_STAGE3_EPOCHS = 20

SEED = 42

HIDDEN_CHOICES: List[List[int]] = [
    [],
    [64],
    [128],
    [256],
    [128, 64],
    [256, 128],
    [256, 128, 64],
    [512, 256],
    [512, 256, 128],
]

LR_CHOICES = [1e-4, 3e-4, 5e-4, 1e-3, 3e-3, 5e-3, 1e-2]
WD_CHOICES = [0.0, 1e-6, 1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]
RANK_W_CHOICES = [0.1, 0.25, 0.5, 0.75, 1.0]
BATCH_CHOICES = [64, 128, 256]
TIEBREAK_CHOICES = [0.05, 0.1, 0.2, 0.25, 0.30, 0.35]


# ----- Utilities -------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)


def ensure_dir(d: str) -> None:
    Path(d).mkdir(parents=True, exist_ok=True)


def run_train_selector(
    out_dir: str,
    device: str,
    *,
    collated_jsonl: str | None,
    features_jsonl: str | None,
    list_input: str | None,
    mlp_layers_spec: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    ranking_weight: float,
    latency_tiebreak_strength: float,
    include_features_file: str | None,
    run_tag: str,
    compute_perm_importance: bool,
    seed: int,
    n_folds: int,
    early_stop_metric: str,
    early_stop_mode: str,
    early_stop_patience: int,
    early_stop_min_delta: float,
) -> str:
    """Launch train_selector.py for one trial and return the run directory."""
    cmd = [
        "python",
        "train_selector.py",
        "--out_dir", out_dir,
        "--device", device,
        "--mlp_layers", mlp_layers_spec,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        "--weight_decay", str(weight_decay),
        "--ranking_weight", str(ranking_weight),
        "--latency_tiebreak_strength", str(latency_tiebreak_strength),
        "--run_tag", run_tag,
        "--normalize",
        "--seed", str(seed),
        "--n_folds", str(n_folds),
        "--early_stop_metric", early_stop_metric,
        "--early_stop_mode", early_stop_mode,
        "--early_stop_patience", str(early_stop_patience),
        "--early_stop_min_delta", str(early_stop_min_delta),
    ]

    if list_input:
        cmd += ["--list_input", list_input]
    else:
        if not collated_jsonl or not features_jsonl:
            raise ValueError("Provide --list_input or both --collated_jsonl and --features_jsonl.")
        cmd += ["--collated_jsonl", collated_jsonl, "--features_jsonl", features_jsonl]

    if include_features_file:
        cmd += ["--include_features", f"@{include_features_file}"]

    if compute_perm_importance:
        cmd += ["--compute_perm_importance"]

    env = os.environ.copy()
    if device.startswith("cuda:") and ":" in device:
        env["CUDA_VISIBLE_DEVICES"] = device.split(":")[1]

    print("Launching:", " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)

    run_dir = str(Path(out_dir) / run_tag)
    if not Path(run_dir).exists():
        # Fallback to most recent subdir if train script renamed the run dir
        time.sleep(0.5)
        subdirs = sorted(
            [p for p in Path(out_dir).glob("*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if subdirs:
            run_dir = str(subdirs[0])
    return run_dir


def read_cv_metrics(run_dir: str) -> Dict[str, Any]:
    p = Path(run_dir) / "cv_metrics.json"
    if not p.exists():
        raise FileNotFoundError(f"cv_metrics.json not found in {run_dir}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def choose_within_accuracy_epsilon(trials: List[Dict[str, Any]], epsilon: float = 0.01, k: int | None = None) -> List[Dict[str, Any]]:
    """Keep trials within epsilon of the best accuracy, then sort by lower latency."""
    if not trials:
        return []
    accs = [r["metrics"].get("val_correct_rate_mean", 0.0) for r in trials]
    best_acc = max(accs)
    filtered = [r for r in trials if r["metrics"].get("val_correct_rate_mean", 0.0) >= (best_acc - epsilon)]
    filtered_sorted = sorted(
        filtered,
        key=lambda r: r["metrics"].get("val_latency_over_min_correct_mean", 1e9),
    )
    return filtered_sorted[:k] if k is not None else filtered_sorted


def trial_key(metrics: Dict[str, Any]) -> Tuple[float, float]:
    """Sort by (-accuracy, +latency_over_min_correct)."""
    a = metrics.get("val_correct_rate_mean", 0.0)
    b = metrics.get("val_latency_over_min_correct_mean", 1e9)
    return (-a, b)


def choose_top(trials: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    return sorted(trials, key=lambda r: trial_key(r["metrics"]))[:k]


# ----- Stages ----------------------------------------------------------------

def stage1(args: argparse.Namespace) -> List[Dict[str, Any]]:
    print("=== Stage 1: Architecture + hyperparameters (broad search) ===")
    results: List[Dict[str, Any]] = []

    for t in range(args.stage1_trials):
        mlp = random.choice(HIDDEN_CHOICES)
        lr = random.choice(LR_CHOICES)
        wd = random.choice(WD_CHOICES)
        rw = random.choice(RANK_W_CHOICES)
        bs = random.choice(BATCH_CHOICES)
        s = random.choice(TIEBREAK_CHOICES)

        mlp_spec = ",".join(map(str, mlp)) if mlp else ""
        tag = f"stage1_t{t}_mlp{('-'.join(map(str, mlp)) if mlp else 'lin')}_lr{lr}_wd{wd}_rw{rw}_bs{bs}_s{s}"

        run_dir = run_train_selector(
            out_dir=args.out_dir,
            device=args.device,
            collated_jsonl=args.collated_jsonl,
            features_jsonl=args.features_jsonl,
            list_input=args.list_input,
            mlp_layers_spec=mlp_spec,
            epochs=args.stage1_epochs,
            batch_size=bs,
            lr=lr,
            weight_decay=wd,
            ranking_weight=rw,
            latency_tiebreak_strength=s,
            include_features_file=None,       # ALL features
            run_tag=tag,
            compute_perm_importance=False,    # not needed now
            seed=args.seed,
            n_folds=args.n_folds,
            early_stop_metric=args.early_stop_metric,
            early_stop_mode=args.early_stop_mode,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
        )
        metrics = read_cv_metrics(run_dir)
        results.append({
            "trial": t,
            "mlp_layers": mlp,
            "lr": lr,
            "weight_decay": wd,
            "ranking_weight": rw,
            "batch_size": bs,
            "latency_tiebreak_strength": s,
            "run_dir": run_dir,
            "metrics": metrics,
        })
        print(f"Stage1 trial {t}: {metrics}")

    results_sorted = choose_top(results, len(results))
    with open(Path(args.out_dir) / "stage1_results.json", "w", encoding="utf-8") as f:
        json.dump(results_sorted, f, indent=2)
    return results_sorted


def stage2(args: argparse.Namespace, top_archs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("=== Stage 2: Using ALL features for top architectures ===")
    out: List[Dict[str, Any]] = []
    kept_archs = choose_within_accuracy_epsilon(top_archs, epsilon=args.accuracy_epsilon, k=args.stage2_top_archs)

    for i, cand in enumerate(kept_archs):
        mlp = cand["mlp_layers"]
        mlp_spec = ",".join(map(str, mlp)) if mlp else ""
        tag = f"stage2_a{i}_allfeatures"

        run_dir = run_train_selector(
            out_dir=args.out_dir,
            device=args.device,
            collated_jsonl=args.collated_jsonl,
            features_jsonl=args.features_jsonl,
            list_input=args.list_input,
            mlp_layers_spec=mlp_spec,
            epochs=args.stage2_epochs,
            batch_size=cand["batch_size"],
            lr=cand["lr"],
            weight_decay=cand["weight_decay"],
            ranking_weight=cand["ranking_weight"],
            latency_tiebreak_strength=cand["latency_tiebreak_strength"],
            include_features_file=None,       # ALL features
            run_tag=tag,
            compute_perm_importance=False,
            seed=args.seed,
            n_folds=args.n_folds,
            early_stop_metric=args.early_stop_metric,
            early_stop_mode=args.early_stop_mode,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
        )
        metrics = read_cv_metrics(run_dir)
        out.append({
            "from_arch": mlp,
            "topK": None,
            "features_file": None,
            "features": None,
            "run_dir": run_dir,
            "metrics": metrics,
        })
        print(f"Stage2 arch#{i} (ALL features): {metrics}")

    out_sorted = choose_within_accuracy_epsilon(out, epsilon=args.accuracy_epsilon)
    with open(Path(args.out_dir) / "stage2_results.json", "w", encoding="utf-8") as f:
        json.dump(out_sorted, f, indent=2)
    return out_sorted


def stage3(args: argparse.Namespace, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    print("=== Stage 3: Smarter search (explore + focus) on top candidates ===")
    results: List[Dict[str, Any]] = []
    top_candidates = choose_within_accuracy_epsilon(candidates, epsilon=args.accuracy_epsilon, k=args.stage3_top_candidates)

    explore_trials = int(round(args.stage3_trials * args.stage3_explore_frac))
    focus_trials = max(0, args.stage3_trials - explore_trials)

    for ci, cand in enumerate(top_candidates):
        arch = cand.get("from_arch", [])
        mlp_spec = ",".join(map(str, arch)) if arch else ""

        # Phase 1: explore
        for t in range(explore_trials):
            lr = random.choice(LR_CHOICES)
            wd = random.choice(WD_CHOICES)
            rw = random.choice(RANK_W_CHOICES)
            bs = random.choice(BATCH_CHOICES)
            s = random.choice(TIEBREAK_CHOICES)
            tag = f"stage3_c{ci}_t{t}"

            run_dir = run_train_selector(
                out_dir=args.out_dir,
                device=args.device,
                collated_jsonl=args.collated_jsonl,
                features_jsonl=args.features_jsonl,
                list_input=args.list_input,
                mlp_layers_spec=mlp_spec,
                epochs=args.stage3_epochs,
                batch_size=bs,
                lr=lr,
                weight_decay=wd,
                ranking_weight=rw,
                latency_tiebreak_strength=s,
                include_features_file=None,   # ALL features
                run_tag=tag,
                compute_perm_importance=False,
                seed=args.seed,
                n_folds=args.n_folds,
                early_stop_metric=args.early_stop_metric,
                early_stop_mode=args.early_stop_mode,
                early_stop_patience=args.early_stop_patience,
                early_stop_min_delta=args.early_stop_min_delta,
            )
            metrics = read_cv_metrics(run_dir)
            results.append({
                "candidate_index": ci,
                "trial": t,
                "mlp_layers": arch,
                "features_file": None,
                "lr": lr,
                "weight_decay": wd,
                "ranking_weight": rw,
                "batch_size": bs,
                "latency_tiebreak_strength": s,
                "run_dir": run_dir,
                "metrics": metrics,
                "search_policy": "explore",
            })
            print(f"Stage3 cand#{ci} t{t} [explore]: {metrics}")

        # Phase 2: focus near best-so-far
        if focus_trials > 0:
            cand_results = [r for r in results if r["candidate_index"] == ci]
            pool = choose_within_accuracy_epsilon(cand_results, epsilon=args.accuracy_epsilon)
            base = pool[0] if pool else cand_results[0]

            best_lr = float(base["lr"])
            best_wd = float(base["weight_decay"])
            best_rw = float(base["ranking_weight"])
            best_s = float(base["latency_tiebreak_strength"])

            def nearest_choice(v: float, choices: List[float]) -> float:
                return min(choices, key=lambda a: abs(a - v))

            rw_neighbors = sorted(set([best_rw, nearest_choice(best_rw, RANK_W_CHOICES)]))
            s_neighbors = sorted(set([best_s, nearest_choice(best_s, TIEBREAK_CHOICES)]))

            import math

            def sample_lognormal_around(v: float, spread: float, choices: List[float]) -> float:
                mu = math.log(max(1e-9, v))
                x = math.exp(random.gauss(mu, spread))
                return nearest_choice(x, choices)

            start_t = explore_trials
            for j in range(focus_trials):
                t = start_t + j
                lr = sample_lognormal_around(best_lr, 0.5, LR_CHOICES)
                wd = sample_lognormal_around(best_wd, 0.5, WD_CHOICES)
                rw = random.choice(rw_neighbors)
                s = random.choice(s_neighbors)
                bs = random.choice(BATCH_CHOICES)
                tag = f"stage3_c{ci}_t{t}"

                run_dir = run_train_selector(
                    out_dir=args.out_dir,
                    device=args.device,
                    collated_jsonl=args.collated_jsonl,
                    features_jsonl=args.features_jsonl,
                    list_input=args.list_input,
                    mlp_layers_spec=mlp_spec,
                    epochs=args.stage3_epochs,
                    batch_size=bs,
                    lr=lr,
                    weight_decay=wd,
                    ranking_weight=rw,
                    latency_tiebreak_strength=s,
                    include_features_file=None,   # ALL features
                    run_tag=tag,
                    compute_perm_importance=False,
                    seed=args.seed,
                    n_folds=args.n_folds,
                    early_stop_metric=args.early_stop_metric,
                    early_stop_mode=args.early_stop_mode,
                    early_stop_patience=args.early_stop_patience,
                    early_stop_min_delta=args.early_stop_min_delta,
                )
                metrics = read_cv_metrics(run_dir)
                results.append({
                    "candidate_index": ci,
                    "trial": t,
                    "mlp_layers": arch,
                    "features_file": None,
                    "lr": lr,
                    "weight_decay": wd,
                    "ranking_weight": rw,
                    "batch_size": bs,
                    "latency_tiebreak_strength": s,
                    "run_dir": run_dir,
                    "metrics": metrics,
                    "search_policy": "focus",
                })
                print(f"Stage3 cand#{ci} t{t} [focus]: {metrics}")

    results_sorted = choose_within_accuracy_epsilon(results, epsilon=args.accuracy_epsilon)
    with open(Path(args.out_dir) / "stage3_results.json", "w", encoding="utf-8") as f:
        json.dump(results_sorted, f, indent=2)
    return results_sorted


# ----- Entry point -----------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    # Inputs
    ap.add_argument("--collated_jsonl", type=str, default=None)
    ap.add_argument("--features_jsonl", type=str, default=None)
    ap.add_argument("--list_input", type=str, default=None, help="Odd lines collated.jsonl, even lines features.jsonl.")
    # Outputs
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--accuracy_epsilon", type=float, default=0.01, help="Accuracy tolerance for epsilon filtering.")
    # Early stopping
    ap.add_argument("--early_stop_metric", type=str, default="val_correct_rate")
    ap.add_argument("--early_stop_mode", type=str, choices=["max", "min"], default="max")
    ap.add_argument("--early_stop_patience", type=int, default=5)
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    # Budgets
    ap.add_argument("--stage1_trials", type=int, default=DEF_STAGE1_TRIALS)
    ap.add_argument("--stage1_epochs", type=int, default=DEF_STAGE1_EPOCHS)
    ap.add_argument("--stage2_top_archs", type=int, default=DEF_STAGE2_TOP_ARCHS)
    ap.add_argument("--stage2_epochs", type=int, default=DEF_STAGE2_EPOCHS)
    ap.add_argument("--stage3_top_candidates", type=int, default=DEF_STAGE3_TOP_CANDIDATES)
    ap.add_argument("--stage3_trials", type=int, default=DEF_STAGE3_TRIALS)
    ap.add_argument("--stage3_epochs", type=int, default=DEF_STAGE3_EPOCHS)
    ap.add_argument("--stage3_explore_frac", type=float, default=0.5, help="Fraction of Stage-3 trials for exploration.")

    args = ap.parse_args()

    ensure_dir(args.out_dir)
    set_seed(args.seed)

    s1 = stage1(args)
    s1 = choose_within_accuracy_epsilon(s1, epsilon=args.accuracy_epsilon)
    top_archs = s1[:args.stage2_top_archs]

    s2 = stage2(args, top_archs)
    if len(s2) == 0:
        raise RuntimeError("Stage 2 produced no results.")

    s3 = stage3(args, s2)
    s3 = choose_within_accuracy_epsilon(s3, epsilon=args.accuracy_epsilon)
    best_final = s3[0]

    with open(Path(args.out_dir) / "best_config.json", "w", encoding="utf-8") as f:
        json.dump(best_final, f, indent=2)
    print("\nBest configuration:", json.dumps(best_final, indent=2))


if __name__ == "__main__":
    main()