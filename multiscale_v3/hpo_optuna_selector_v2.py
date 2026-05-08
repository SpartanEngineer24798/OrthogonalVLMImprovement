#!/usr/bin/env python3
"""
Optuna HPO for the Cross-Attn selector (train_v2.py).

Goals:
 - Search architectures with priors from recent ablations (queries~32, depth=1, logsumexp pooling, >=6 heads).
 - Support multiple benchmarks at once from a single pairs file (e.g., ss, ssv2, ss_pro) and optimize a balanced aggregate (harmonic mean).
- Share a single on-disk DINO token cache across trials.
- Report per-dataset & aggregated metrics; optional final 5-fold refit of the best arch.

Example (one pairs file containing ALL datasets, alternating lines of <jsonl> and <images_root>):
  python hpo_optuna_selector_v2.py \\
      --pairs-file pairs.txt \\
      --cache-dir ./cache/dino_tokens \
      --out-root ./hpo_v2 \
      --study-name selector_arch_search_v2 \
      --aggregate harmonic \
      --monitor val_correct_rate \
      --n-trials 60

Each pairs-file should list alternating lines: <jsonl> then <images_root>.
"""
import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import optuna
from optuna.pruners import SuccessiveHalvingPruner
from optuna.samplers import TPESampler

# Import the user's training module
import train_v2 as T

try:
    import wandb  # type: ignore
except Exception:  # pragma: no cover
    wandb = None  # type: ignore


# --------------------------- Helpers ---------------------------

def _atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _read_pairs_file(pairs_file: str) -> List[Tuple[str, str]]:
    lines = [l.strip() for l in Path(pairs_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) % 2 != 0:
        raise ValueError(f"{pairs_file}: must contain pairs of lines: jsonl then images_root.")
    return [(lines[i], lines[i + 1]) for i in range(0, len(lines), 2)]


def make_cv_indices(n: int, k: int, seed: int, shuffle: bool) -> List[Tuple[np.ndarray, np.ndarray]]:
    idxs = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idxs)
    folds = np.array_split(idxs, k)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train_idx, val_idx))
    return splits


# --------------------------- CV Runner ---------------------------

def run_cv_for_dataset(
    base_ds: T.MultiLabelJsonlDataset,
    cfg: T.Config,
    extractor: T.Dinov3PatchExtractor,
    device: torch.device,
    out_dir: Path,
    trial: Optional[optuna.trial.Trial] = None,
) -> float:
    """Runs K-fold CV on a single dataset and returns the mean validation metric."""
    metric_key = cfg.monitor
    cv_splits = make_cv_indices(n=len(base_ds), k=cfg.k_folds, seed=cfg.seed, shuffle=(not cfg.no_shuffle_folds))
    fold_vals: List[float] = []

    for fold_id, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        train_ds = torch.utils.data.Subset(base_ds, train_idx)
        val_ds = torch.utils.data.Subset(base_ds, val_idx)
        res = T.run_fold(fold_id, train_ds, val_ds, cfg, extractor, device, out_dir)
        val = float(res.get(metric_key, 0.0))
        fold_vals.append(val)

        # Report interim means for pruning
        if trial is not None:
            trial.report(float(np.mean(fold_vals)), step=fold_id)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return float(np.mean(fold_vals)) if fold_vals else 0.0


def aggregate_scores(vals: List[float], kind: str) -> float:
    if not vals:
        return 0.0
    if kind == "mean":
        return float(np.mean(vals))
    if kind == "min":
        return float(np.min(vals))
    # harmonic (default): penalizes imbalance so that all datasets must perform well
    eps = 1e-9
    return float(len(vals) / (sum(1.0 / max(v, eps) for v in vals) + eps))


# --------------------------- Optuna Objective ---------------------------

def make_objective(
    datasets: List[T.MultiLabelJsonlDataset],
    base_cfg: T.Config,
    extractor: T.Dinov3PatchExtractor,
    out_root: Path,
    device_index: int,
    aggregate: str,
    depth_choices: List[int],
    query_choices_logsum: List[int],
    query_choices_mean: List[int],
    head_choices: List[int],
    epochs_min: int,
    epochs_max: int,
    wandb_project: Optional[str],
    wandb_entity: Optional[str],
    wandb_mode: Optional[str],
    study_name: str, wandb_tags: Optional[str],
):
    device = torch.device(f"cuda:{device_index}")
    d_model = extractor.embed_dim

    def build_cfg_from_trial(trial: optuna.Trial) -> T.Config:
        cfg = T.Config(**asdict(base_cfg))  # shallow copy

        # ---- Architecture (focus of this study) ----
        cfg.pool = trial.suggest_categorical("pool", ["logsumexp", "mean"])
        # Conditional query choices, but avoid Optuna "dynamic value space" by using distinct names.
        if cfg.pool == "logsumexp":
            cfg.num_queries = trial.suggest_categorical(
                "num_queries_logsumexp", query_choices_logsum
            )
        else:
            cfg.num_queries = trial.suggest_categorical(
                "num_queries_mean", query_choices_mean
            )
        cfg.depth = trial.suggest_categorical("depth", depth_choices)
        cfg.num_heads = trial.suggest_categorical("num_heads", head_choices)

        # Validity: heads must divide d_model (ViT-S: 384)
        if d_model % cfg.num_heads != 0:
            raise optuna.TrialPruned()

        cfg.mlp_ratio = trial.suggest_float("mlp_ratio", 3.0, 6.0)
        cfg.attn_dropout = trial.suggest_float("attn_dropout", 0.0, 0.10)
        cfg.dropout = trial.suggest_float("dropout", 0.0, 0.30)

        # ---- Optimization ----
        cfg.optimizer = trial.suggest_categorical("optimizer", ["adamw", "sgd"])
        cfg.lr = trial.suggest_float("lr", 3e-5, 3e-3, log=True)
        cfg.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        if cfg.optimizer == "sgd":
            cfg.momentum = trial.suggest_float("momentum", 0.85, 0.99)
        cfg.epochs = trial.suggest_int("epochs", epochs_min, epochs_max)

        # ---- Loss shaping knobs (small regularization) ----
        cfg.ranking_weight = trial.suggest_float("ranking_weight", 0.0, 0.3)
        cfg.latency_tiebreak_strength = trial.suggest_float("latency_tiebreak_strength", 0.0, 0.3)

        # ---- Fixed/runtime ----
        cfg.k_folds = min(base_cfg.k_folds, 3)  # faster during search
        cfg.amp = True
        cfg.freeze_backbone = True
        cfg.precompute_cache = True
        cfg.cache_fp16 = True
        cfg.monitor = base_cfg.monitor
        cfg.mode = base_cfg.mode

        return cfg

    def _objective(trial: optuna.Trial) -> float:
        # Per-trial output folder
        trial_out = out_root / f"trial_{trial.number:04d}"
        trial_out.mkdir(parents=True, exist_ok=True)

        wb_run = None
        if (wandb is not None) and (wandb_project is not None) and (wandb_mode != 'disabled'):
            _tags = [t.strip() for t in (wandb_tags or '').split(',') if t and t.strip()]
            wb_run = wandb.init(project=wandb_project,
                                entity=(wandb_entity or None),
                                group=study_name,
                                job_type='hpo',
                                name=f"{study_name}-t{trial.number:04d}",
                                mode=(wandb_mode or 'online'),
                                tags=_tags,
                                reinit=True)

        cfg = build_cfg_from_trial(trial)
        cfg.use_wandb = True
        if (wandb is not None) and (getattr(wandb, 'run', None) is not None):
            try:
                wandb.config.update({**trial.params, 'monitor': base_cfg.monitor, 'aggregate': aggregate}, allow_val_change=True)
            except Exception:
                pass

        cfg.out_dir = str(trial_out)

        # Run CV on each dataset and aggregate
        per_dataset_means: List[float] = []
        for di, ds in enumerate(datasets):
            ds_out = trial_out / f"ds{di:02d}"
            ds_out.mkdir(parents=True, exist_ok=True)
            mean_metric = run_cv_for_dataset(ds, cfg, extractor, device, ds_out, trial)
            per_dataset_means.append(mean_metric)

        agg = aggregate_scores(per_dataset_means, aggregate)
        if (wandb is not None) and (getattr(wandb, 'run', None) is not None):
            try:
                wandb.summary['value'] = float(agg)
            except Exception:
                pass

        # Track "best_so_far.json" at study root
        record = {
            "value": float(agg),
            "aggregate": aggregate,
            "metric": cfg.monitor,
            "trial_number": int(trial.number),
            "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "per_dataset_means": per_dataset_means,
            "params": dict(trial.params),
            "out_dir_hint": cfg.out_dir,
        }
        best_path = out_root / "best_so_far.json"
        try:
            if best_path.exists():
                prev = json.loads(best_path.read_text())
                pv = float(prev.get("value", -1e9))
                if agg > pv:
                    _atomic_write_json(best_path, record)
            else:
                _atomic_write_json(best_path, record)
        except Exception:
            pass

        if (wandb is not None) and (getattr(wandb, 'run', None) is not None):
            try:
                wandb.finish()
            except Exception:
                pass
        return float(agg)

    return _objective


# --------------------------- CLI ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Optuna HPO for Cross-Attn selector architectures (train_v2.py)")

    # Datasets: a single pairs file listing ALL datasets (alternating lines jsonl, images_root)
    p.add_argument("--pairs-file", type=str, required=True,
                   help="Single text file with alternating lines: <jsonl> then <images_root> for ALL datasets.")

    # Cache & outputs
    p.add_argument("--cache-dir", type=str, required=True, help="On-disk DINO token cache (shared across trials)")
    p.add_argument("--out-root", type=str, required=True, help="Root dir for trials and best_so_far.json")

    # Runtime / training
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--gpu-index", type=int, default=0)

    # Metric & aggregation across datasets
    p.add_argument("--monitor", type=str, default="val_correct_rate",
                   choices=[
                       "val_correct_rate",
                       "val_best_bucket_rate",
                       "val_suboptimal_valid_rate",
                       "val_invalid_rate",
                       "val_latency_over_min_correct",
                       "val_acc_vs_oracle",
                       "val_top1_canonical",
                   ])
    p.add_argument("--mode", type=str, default="max", choices=["max", "min"])
    p.add_argument("--aggregate", type=str, default="harmonic", choices=["harmonic", "mean", "min"])
    p.add_argument("--epochs-min", type=int, default=50, help="Lower bound for epochs search space")
    p.add_argument("--epochs-max", type=int, default=80, help="Upper bound for epochs search space")
    p.add_argument("--early-stop-patience", type=int, default=12, help="Patience (epochs) for early stopping")

    # Search spaces (reduced)
    p.add_argument("--depth-choices", type=int, nargs="+", default=[1, 2])
    p.add_argument("--query-choices-logsum", type=int, nargs="+", default=[24, 32, 40])
    p.add_argument("--query-choices-mean", type=int, nargs="+", default=[16, 24, 32])
    # Heads: drop 4 to shrink space; 6/8 divide 384 cleanly
    p.add_argument("--head-choices", type=int, nargs="+", default=[6, 8])

    # Optuna study
    p.add_argument("--study-name", type=str, required=True)
    p.add_argument("--storage", type=str, default=None, help="e.g., sqlite:///study.db (default: in-memory)")
    p.add_argument("--n-trials", type=int, default=60)
    p.add_argument("--timeout", type=int, default=None, help="Seconds; overrides n-trials if set")

    # Optional final refit
    p.add_argument("--refit", action="store_true", help="Run a longer 5-fold refit with best params after HPO")

    # W&B
    p.add_argument('--wandb-project', type=str, default=None)
    p.add_argument('--wandb-entity', type=str, default=None)
    p.add_argument('--wandb-mode', type=str, default=None, choices=['online','offline','disabled'])
    p.add_argument('--wandb-tags', type=str, default=None, help='Comma-separated tags')

    return p.parse_args()


def main():
    args = parse_args()

    # -------- Build per-dataset objects --------
    datasets: List[T.MultiLabelJsonlDataset] = []
    pairs = _read_pairs_file(args.pairs_file)
    # Each (jsonl, images_root) pair is treated as its OWN dataset so we can aggregate across benchmarks
    tmp_cfg = T.Config(pairs_file=None, jsonl=None, images=None)
    for (jsonl_path, images_root) in pairs:
        ds = T.MultiLabelJsonlDataset([(jsonl_path, images_root)],
                                      latency_tiebreak_strength=tmp_cfg.latency_tiebreak_strength)
        datasets.append(ds)

    # -------- Device & extractor (once) --------
    device = torch.device(f"cuda:{args.gpu_index}")
    extractor = T.Dinov3PatchExtractor("facebook/dinov3-vits16-pretrain-lvd1689m", device=str(device), freeze=True)

    # -------- Precompute cache (once) --------
    base_cfg = T.Config(
        pairs_file=None, jsonl=None, images=None,
        cache_dir=args.cache_dir, precompute_cache=True, cache_fp16=True,
        device=str(device),
        batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, k_folds=3,
        monitor=args.monitor, mode=args.mode,
    )
    # Share a single cache folder across all datasets
    cache = T.DinoTokenCache(extractor, base_cfg)
    print("[precompute] Building/validating DINO token cache across all datasets (one-time)...")
    for ds in datasets:
        for i in range(len(ds)):
            pth, *_ = ds[i]
            cache.get_or_build(pth)

    # -------- Prepare study --------
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    sampler = TPESampler(seed=args.seed, multivariate=True, group=True)
    pruner = SuccessiveHalvingPruner(min_resource=1, reduction_factor=2, min_early_stopping_rate=0)

    study = optuna.create_study(
        study_name=args.study_name,
        direction="maximize" if base_cfg.mode == "max" else "minimize",
        sampler=sampler,
        pruner=pruner,
        storage=args.storage,
        load_if_exists=True,
    )

    # Base cfg for objective; fields that trials override are set here to reasonable defaults
    base_cfg_for_trials = T.Config(
        pairs_file=None, jsonl=None, images=None,
        dinov3_id="facebook/dinov3-vits16-pretrain-lvd1689m",
        early_stop_patience=args.early_stop_patience,
        freeze_backbone=True,
        num_queries=32,
        num_heads=6,
        depth=1,
        mlp_ratio=4.0,
        attn_dropout=0.0,
        dropout=0.1,
        epochs=args.epochs_max,
        batch_size=args.batch_size,
        lr=1e-3,
        weight_decay=0.0,
        optimizer="adamw",
        momentum=0.9,
        num_workers=args.num_workers,
        amp=True,
        k_folds=3,
        no_shuffle_folds=False,
        seed=args.seed,
        monitor=args.monitor,
        mode=args.mode,
        ranking_weight=0.0,
        latency_tiebreak_strength=0.0,
        precompute_cache=True,
        cache_dir=args.cache_dir,
        cache_fp16=True,
        cache_rebuild=False,
        cache_strict_mtime=True,
        cache_on_miss=True,
        device=str(device),
        out_dir=str(out_root / "trial_placeholder"),
        save_name="best.pt",
        print_every=50,
        pool="logsumexp",
    )

    objective = make_objective(
        datasets=datasets,
        base_cfg=base_cfg_for_trials,
        extractor=extractor,
        out_root=out_root,
        device_index=args.gpu_index,
        aggregate=args.aggregate,
        depth_choices=args.depth_choices,
        query_choices_logsum=args.query_choices_logsum,
        query_choices_mean=args.query_choices_mean,
        head_choices=args.head_choices,
        epochs_min=args.epochs_min,
        epochs_max=args.epochs_max,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_mode=args.wandb_mode,
        study_name=args.study_name,
        wandb_tags=args.wandb_tags,
    )

    study.optimize(
        objective,
        n_trials=None if args.timeout is not None else args.n_trials,
        timeout=args.timeout,
        gc_after_trial=True,
    )

    print("\n=== HPO Summary (ARCH SEARCH) ===")
    print(f"Trials: {len(study.trials)}")
    if study.best_trial is not None:
        print(f"Best aggregated {args.monitor} ({args.aggregate} across datasets): {study.best_value:.6f}")
        print("Best params:")
        for k, v in sorted(study.best_trial.params.items()):
            print(f"  {k}: {v}")

    # -------- Optional final 5-fold refit (per dataset) --------
    if args.refit and study.best_trial is not None:
        print("\n[refit] Running final 5-fold refit with best params on each dataset ...")

        # Rebuild cfg with best params
        best = study.best_trial
        cfg = T.Config(**asdict(base_cfg_for_trials))
        # Apply best-found params
        cfg.pool = best.params.get("pool", cfg.pool)
        # Handle split param names for num_queries depending on pool.
        if cfg.pool == "logsumexp":
            cfg.num_queries = best.params.get(
                "num_queries_logsumexp",
                best.params.get("num_queries", cfg.num_queries)
            )
        else:
            cfg.num_queries = best.params.get(
                "num_queries_mean",
                best.params.get("num_queries", cfg.num_queries)
            )
        cfg.depth = best.params.get("depth", cfg.depth)
        cfg.num_heads = best.params.get("num_heads", cfg.num_heads)
        cfg.mlp_ratio = best.params.get("mlp_ratio", cfg.mlp_ratio)
        cfg.attn_dropout = best.params.get("attn_dropout", cfg.attn_dropout)
        cfg.dropout = best.params.get("dropout", cfg.dropout)
        cfg.optimizer = best.params.get("optimizer", cfg.optimizer)
        cfg.lr = best.params.get("lr", cfg.lr)
        cfg.weight_decay = best.params.get("weight_decay", cfg.weight_decay)
        cfg.momentum = best.params.get("momentum", cfg.momentum)
        cfg.ranking_weight = best.params.get("ranking_weight", cfg.ranking_weight)
        cfg.latency_tiebreak_strength = best.params.get("latency_tiebreak_strength", cfg.latency_tiebreak_strength)

        cfg.k_folds = 5
        cfg.epochs = max(best.params.get("epochs", cfg.epochs), 20)  # extend training for final refit

        per_dataset_final: List[float] = []
        for di, ds in enumerate(datasets):
            ds_out = out_root / "best_refit" / f"ds{di:02d}"
            ds_out.mkdir(parents=True, exist_ok=True)
            cfg.out_dir = str(ds_out)
            mean_metric = run_cv_for_dataset(ds, cfg, extractor, device, ds_out, trial=None)
            per_dataset_final.append(mean_metric)
            print(f"  Dataset {di:02d} mean {cfg.monitor}: {mean_metric:.6f}")

        agg_final = aggregate_scores(per_dataset_final, args.aggregate)
        print(f"[refit] Aggregated ({args.aggregate}) mean {cfg.monitor}: {agg_final:.6f}")


if __name__ == "__main__":
    main()
