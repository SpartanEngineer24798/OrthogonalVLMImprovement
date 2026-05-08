"""
Overhauled Optuna HPO for the Cross-Attn selector (train_v2.py).

Major changes vs the original v2:
 - Two-stage architecture selection (Stage A = wide & cheap, Stage B = focused).
 - Fixed SGD-only optimizer during HPO (apples-to-apples across architectures).
 - Strict head validity pre-check (skip architectures where num_heads ∤ embed_dim).
 - Robust CUDA OOM backoff (halve batch size & retry per fold).
 - Per-architecture directories + best_so_far.json per stage.
 - Stage-A numeric report and final Top-3 report/artifacts.
 - Keeps DINO token cache precompute-once behavior.
 - Aggregation across datasets supports: harmonic | mean | min (no weighted harmonic in this version).

Example migration from your previous v2 invocation:
  python hpo_optuna_selector_v2.py \
      --pairs-file pairs.txt \
      --cache-dir /share_1/users/eddie/multiscale_v3/v2/train/features_cache \
      --out-root /share_1/users/eddie/multiscale_v3/v2/sweep2 \
      --study-name sweep_v2_params2 \
      --wandb-project trainv2_sweep2 \
      --aggregate harmonic \
      --monitor val_correct_rate \
      --stage-a-trials 8 --stage-a-epochs-min 35 --stage-a-epochs-max 55 \
      --stage-b-topk 6 --stage-b-trials 32 --stage-b-epochs-min 50 --stage-b-epochs-max 85

Notes:
 - Weighted harmonic mean is intentionally NOT implemented per request.
 - During search, CV uses 3 folds; optional 5-fold refit for top-K' finalists.
"""

import argparse
import json
import itertools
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


def arch_tag(num_heads: int, pool: str, depth: int, num_queries: int) -> str:
    return f"h{num_heads}_p{pool}_d{depth}_q{num_queries}"


# --------------------------- CV Runner (with OOM backoff) ---------------------------

def run_cv_for_dataset(
    base_ds: T.MultiLabelJsonlDataset,
    cfg: T.Config,
    extractor: T.Dinov3PatchExtractor,
    device: torch.device,
    out_dir: Path,
    trial: Optional[optuna.trial.Trial] = None,
    reset_batch_to: Optional[int] = None,   # if provided, reset cfg.batch_size at dataset start (used in refit)
) -> float:
    """
    Runs K-fold CV on a single dataset and returns the mean validation metric.

    Robust OOM handling:
      - If a RuntimeError contains 'out of memory' and batch_size > 1, halve batch and retry the SAME fold.
      - Repeat down to batch_size == 1; still OOM -> re-raise so Optuna can handle it.
      - For refit runs, reset cfg.batch_size to user default per dataset via reset_batch_to.
    """
    metric_key = cfg.monitor
    if reset_batch_to is not None:
        cfg.batch_size = int(reset_batch_to)

    cv_splits = make_cv_indices(n=len(base_ds), k=cfg.k_folds, seed=cfg.seed, shuffle=(not cfg.no_shuffle_folds))
    fold_vals: List[float] = []

    for fold_id, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        train_ds = torch.utils.data.Subset(base_ds, train_idx)
        val_ds = torch.utils.data.Subset(base_ds, val_idx)

        while True:
            try:
                res = T.run_fold(fold_id, train_ds, val_ds, cfg, extractor, device, out_dir)
                val = float(res.get(metric_key, 0.0))
                fold_vals.append(val)
                break  # success for this fold
            except RuntimeError as e:
                msg = str(e).lower()
                is_oom = ("out of memory" in msg) or ("cuda out of memory" in msg)
                if is_oom and cfg.batch_size > 1:
                    cfg.batch_size = max(1, cfg.batch_size // 2)
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    print(f"[OOM-backoff] fold {fold_id}: reducing batch_size to {cfg.batch_size} and retrying...")
                    continue
                raise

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


# --------------------------- Objective Factory (SGD-only) ---------------------------

def make_objective_for_arch(
    datasets: List[T.MultiLabelJsonlDataset],
    base_cfg: T.Config,
    extractor: T.Dinov3PatchExtractor,
    out_root: Path,
    device_index: int,
    aggregate: str,
    # fixed architecture:
    pool: str,
    num_queries: int,
    depth: int,
    num_heads: int,
    # budgets:
    epochs_min: int,
    epochs_max: int,
    # logging:
    wandb_project: Optional[str],
    wandb_entity: Optional[str],
    wandb_mode: Optional[str],
    study_name: str,
    wandb_tags: Optional[str],
):
    """
    Returns an Optuna objective that tunes ONLY optimization hyperparams (+dropout knobs) with fixed architecture.
    SGD-only policy is enforced here.
    """
    device = torch.device(f"cuda:{device_index}")

    def build_cfg_from_trial(trial: optuna.Trial) -> T.Config:
        cfg = T.Config(**asdict(base_cfg))  # shallow copy; start from base

        # ---- Fixed Architecture ----
        cfg.pool = pool
        cfg.num_queries = int(num_queries)
        cfg.depth = int(depth)
        cfg.num_heads = int(num_heads)

        # ---- Optimization (SGD-only) ----
        cfg.optimizer = "sgd"
        cfg.lr = trial.suggest_float("lr", 1e-4, 3e-2, log=True)
        cfg.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        cfg.momentum = trial.suggest_float("momentum", 0.85, 0.99)
        cfg.epochs = trial.suggest_int("epochs", int(epochs_min), int(epochs_max))

        # ---- Regularization knobs ----
        cfg.attn_dropout = trial.suggest_float("attn_dropout", 0.0, 0.10)
        cfg.dropout = trial.suggest_float("dropout", 0.0, 0.30)
        # keep mlp_ratio at base to limit search breadth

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
        # Per-trial output folder under the architecture dir (Stage subdir already handled by caller).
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
                                tags=_tags + [f"arch:{arch_tag(num_heads, pool, depth, num_queries)}"],
                                reinit=True)

        cfg = build_cfg_from_trial(trial)
        cfg.use_wandb = True
        if (wandb is not None) and (getattr(wandb, 'run', None) is not None):
            try:
                wandb.config.update({**trial.params,
                                     'monitor': base_cfg.monitor,
                                     'aggregate': aggregate,
                                     'pool': pool,
                                     'num_queries': num_queries,
                                     'depth': depth,
                                     'num_heads': num_heads}, allow_val_change=True)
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

        # Track "best_so_far.json" at study (stage) root (caller will place objective in stage subdir).
        record = {
            "value": float(agg),
            "aggregate": aggregate,
            "metric": cfg.monitor,
            "trial_number": int(trial.number),
            "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "per_dataset_means": per_dataset_means,
            "params": dict(trial.params),
            "out_dir_hint": cfg.out_dir,
            "arch": {
                "pool": pool, "num_queries": num_queries, "depth": depth, "num_heads": num_heads
            }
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


# --------------------------- Reporting ---------------------------

def write_stageA_reports(stageA_records: List[Dict[str, Any]], out_root: Path) -> None:
    """
    stageA_records: list of {"tag": str, "value": float, "arch": {...}, "params": {...}}
    Writes:
      - stageA_results.json (full list)
      - stageA_report.txt (numeric means by factor)
    """
    (out_root / "stageA_results.json").write_text(json.dumps(stageA_records, indent=2), encoding="utf-8")

    # Aggregate by factors
    by_head: Dict[int, List[float]] = {}
    by_pool: Dict[str, List[float]] = {}
    by_depth: Dict[int, List[float]] = {}
    by_q: Dict[int, List[float]] = {}

    for r in stageA_records:
        a = r["arch"]
        v = float(r["value"])
        by_head.setdefault(int(a["num_heads"]), []).append(v)
        by_pool.setdefault(str(a["pool"]), []).append(v)
        by_depth.setdefault(int(a["depth"]), []).append(v)
        by_q.setdefault(int(a["num_queries"]), []).append(v)

    def _mean(d):
        return {k: (float(np.mean(v)) if len(v) > 0 else 0.0) for k, v in sorted(d.items(), key=lambda x: x[0])}

    lines: List[str] = []
    lines.append("[BY_HEAD]")
    for k, v in _mean(by_head).items():
        lines.append(f"{k:<3d} {v:.6f}")
    lines.append("")
    lines.append("[BY_POOL]")
    for k, v in _mean(by_pool).items():
        lines.append(f"{k:<10s} {v:.6f}")
    lines.append("")
    lines.append("[BY_DEPTH]")
    for k, v in _mean(by_depth).items():
        lines.append(f"{k:<3d} {v:.6f}")
    lines.append("")
    lines.append("[BY_NUM_QUERIES]")
    for k, v in _mean(by_q).items():
        lines.append(f"{k:<3d} {v:.6f}")
    lines.append("")

    (out_root / "stageA_report.txt").write_text("\n".join(lines), encoding="utf-8")


# --------------------------- CLI ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Two-stage Optuna HPO for Cross-Attn selector (train_v2.py)")

    # Datasets: a single pairs file listing ALL datasets (alternating lines jsonl, images_root)
    p.add_argument("--pairs-file", type=str, required=True,
                   help="Single text file with alternating lines: <jsonl> then <images_root> for ALL datasets.")

    # Cache & outputs
    p.add_argument("--cache-dir", type=str, required=True, help="On-disk DINO token cache (shared across trials)")
    p.add_argument("--out-root", type=str, required=True, help="Root dir for arch sweeps and reports")
    p.add_argument("--study-name", type=str, required=True, help="Base name; per-arch/stage suffixes are added")

    # Runtime / training defaults
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--early-stop-patience", type=int, default=12, help="Patience (epochs) for early stopping")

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

    # Architecture grid (Cartesian product)
    p.add_argument("--arch-heads", type=int, nargs="+", default=[1, 6, 8, 12])
    p.add_argument("--arch-pools", type=str, nargs="+", default=["logsumexp", "mean"], choices=["logsumexp", "mean"])
    p.add_argument("--arch-depths", type=int, nargs="+", default=[1, 2])
    p.add_argument("--arch-queries", type=int, nargs="+", default=[8, 16, 32, 64])

    # Stage A budgets (breadth, cheap)
    p.add_argument("--stage-a-trials", type=int, default=8)
    p.add_argument("--stage-a-timeout", type=int, default=None, help="Seconds; overrides trials if set")
    p.add_argument("--stage-a-epochs-min", type=int, default=35)
    p.add_argument("--stage-a-epochs-max", type=int, default=55)

    # Stage B budgets (focused)
    p.add_argument("--stage-b-topk", type=int, default=6)
    p.add_argument("--stage-b-trials", type=int, default=32)
    p.add_argument("--stage-b-timeout", type=int, default=None, help="Seconds; overrides trials if set")
    p.add_argument("--stage-b-epochs-min", type=int, default=50)
    p.add_argument("--stage-b-epochs-max", type=int, default=85)

    # Optional stability refit
    p.add_argument("--refit-topk", type=int, default=0, help="Top-K' from Stage B to 5-fold refit; 0 disables")

    # W&B
    p.add_argument('--wandb-project', type=str, default=None)
    p.add_argument('--wandb-entity', type=str, default=None)
    p.add_argument('--wandb-mode', type=str, default=None, choices=['online','offline','disabled'])
    p.add_argument('--wandb-tags', type=str, default=None, help='Comma-separated tags')

    # Optuna storage (optional)
    p.add_argument("--storage", type=str, default=None, help="e.g., sqlite:///study.db (default: in-memory)")

    return p.parse_args()


# --------------------------- Main ---------------------------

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
    cache = T.DinoTokenCache(extractor, base_cfg)
    print("[precompute] Building/validating DINO token cache across all datasets (one-time)...")
    for ds in datasets:
        for i in range(len(ds)):
            pth, *_ = ds[i]
            cache.get_or_build(pth)

    # -------- Prepare root --------
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # -------- Strict head validity pre-check --------
    d_model = int(extractor.embed_dim)
    valid_heads = [h for h in args.arch_heads if (h > 0 and d_model % h == 0)]
    if len(valid_heads) < len(args.arch_heads):
        skipped = sorted(set(args.arch_heads) - set(valid_heads))
        print(f"[filter] Skipping invalid num_heads (not dividing embed_dim={d_model}): {skipped}")
    if not valid_heads:
        raise ValueError("No valid --arch-heads remain after divisibility check.")

    # -------- Build architecture grid --------
    arch_grid = list(itertools.product(valid_heads, args.arch_pools, args.arch_depths, args.arch_queries))
    print(f"[stageA] Total architectures to scan: {len(arch_grid)}")

    # -------- Stage A (breadth) --------
    stageA_records: List[Dict[str, Any]] = []

    for (num_heads, pool, depth, num_queries) in arch_grid:
        tag = arch_tag(num_heads, pool, depth, num_queries)
        arch_root = out_root / tag
        stageA_root = arch_root / "stageA"
        stageA_root.mkdir(parents=True, exist_ok=True)

        # Per-arch Stage-A study
        sampler = TPESampler(seed=args.seed, multivariate=True, group=True)
        pruner = SuccessiveHalvingPruner(min_resource=1, reduction_factor=2, min_early_stopping_rate=0)
        study = optuna.create_study(
            study_name=f"{args.study_name}__{tag}__stageA",
            direction="maximize" if base_cfg.mode == "max" else "minimize",
            sampler=sampler,
            pruner=pruner,
            storage=args.storage,
            load_if_exists=True,
        )

        _base_kwargs_b = asdict(base_cfg)
        _base_kwargs_b.update({
            "early_stop_patience": args.early_stop_patience,
            "num_queries": num_queries,
            "num_heads": num_heads,
            "depth": depth,
            "pool": pool,
            "epochs": args.stage_b_epochs_max,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "optimizer": "sgd",
            "momentum": 0.9,
            "k_folds": 3,
            "out_dir": str(stageA_root / "trial_placeholder"),
            "print_every": 50,
        })
        objective = make_objective_for_arch(
            datasets=datasets,
            base_cfg=T.Config(**_base_kwargs_b),
            extractor=extractor,
            out_root=stageA_root,
            device_index=args.gpu_index,
            aggregate=args.aggregate,
            pool=pool, num_queries=num_queries, depth=depth, num_heads=num_heads,
            epochs_min=args.stage_b_epochs_min, epochs_max=args.stage_b_epochs_max,
            wandb_project=args.wandb_project, wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode, study_name=f"{args.study_name}__{tag}__stageB",
            wandb_tags=args.wandb_tags,
        )

        study.optimize(
            objective,
            n_trials=None if args.stage_a_timeout is not None else args.stage_a_trials,
            timeout=args.stage_a_timeout,
            gc_after_trial=True,
        )

        # Collect best for this architecture (may not exist if study empty)
        if study.best_trial is not None:
            # Read from best_so_far.json for accuracy (contains per-dataset means), else use study.best_value.
            best_path = stageA_root / "best_so_far.json"
            if best_path.exists():
                rec = json.loads(best_path.read_text())
                best_value = float(rec.get("value", float(study.best_value)))
                best_params = dict(rec.get("params", study.best_trial.params))
            else:
                best_value = float(study.best_value)
                best_params = dict(study.best_trial.params)

            stageA_records.append({
                "tag": tag,
                "value": best_value,
                "params": best_params,
                "arch": {"num_heads": num_heads, "pool": pool, "depth": depth, "num_queries": num_queries}
            })

            # Mirror to arch-level best_so_far.json for quick browsing
            _atomic_write_json(arch_root / "best_so_far.json", {
                "stage": "A",
                "value": best_value,
                "params": best_params,
                "arch": {"num_heads": num_heads, "pool": pool, "depth": depth, "num_queries": num_queries},
            })

    # Write Stage-A reports
    write_stageA_reports(stageA_records, out_root)

    if not stageA_records:
        print("[stageA] No successful architectures; exiting.")
        return

    # -------- Stage B (focused) --------
    # Pick top-K by Stage A value
    stageA_sorted = sorted(stageA_records, key=lambda r: r["value"], reverse=True)
    topk = max(0, int(args.stage_b_topk))
    chosen = stageA_sorted[:topk] if topk > 0 else stageA_sorted
    print(f"[stageB] Proceeding with top-{len(chosen)} architectures.")

    stageB_records: List[Dict[str, Any]] = []

    for rec in chosen:
        num_heads = int(rec["arch"]["num_heads"])
        pool = str(rec["arch"]["pool"])
        depth = int(rec["arch"]["depth"])
        num_queries = int(rec["arch"]["num_queries"])
        tag = arch_tag(num_heads, pool, depth, num_queries)

        arch_root = out_root / tag
        stageB_root = arch_root / "stageB"
        stageB_root.mkdir(parents=True, exist_ok=True)

        sampler = TPESampler(seed=args.seed, multivariate=True, group=True)
        pruner = SuccessiveHalvingPruner(min_resource=1, reduction_factor=2, min_early_stopping_rate=0)
        study = optuna.create_study(
            study_name=f"{args.study_name}__{tag}__stageB",
            direction="maximize" if base_cfg.mode == "max" else "minimize",
            sampler=sampler,
            pruner=pruner,
            storage=args.storage,
            load_if_exists=True,
        )

        # Build a single kwargs dict to avoid duplicate keywords (fixes: multiple values for 'early_stop_patience')
        _base_kwargs_a = asdict(base_cfg)
        _base_kwargs_a.update({
            "early_stop_patience": args.early_stop_patience,
            "num_queries": num_queries,
            "num_heads": num_heads,
            "depth": depth,
            "pool": pool,
            "epochs": args.stage_a_epochs_max,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "optimizer": "sgd",
            "momentum": 0.9,
            "k_folds": 3,
            "out_dir": str(stageA_root / "trial_placeholder"),
            "print_every": 50,
        })
        objective = make_objective_for_arch(
            datasets=datasets,
            base_cfg=T.Config(**_base_kwargs_a),
            extractor=extractor,
            out_root=stageA_root,
            device_index=args.gpu_index,
            aggregate=args.aggregate,
            pool=pool, num_queries=num_queries, depth=depth, num_heads=num_heads,
            epochs_min=args.stage_a_epochs_min, epochs_max=args.stage_a_epochs_max,
            wandb_project=args.wandb_project, wandb_entity=args.wandb_entity,
            wandb_mode=args.wandb_mode, study_name=f"{args.study_name}__{tag}__stageA",
            wandb_tags=args.wandb_tags,
        )

        study.optimize(
            objective,
            n_trials=None if args.stage_b_timeout is not None else args.stage_b_trials,
            timeout=args.stage_b_timeout,
            gc_after_trial=True,
        )

        # Read best Stage-B result for this arch
        best_path = stageB_root / "best_so_far.json"
        if best_path.exists():
            brec = json.loads(best_path.read_text())
            stageB_records.append({
                "tag": tag,
                "value": float(brec.get("value", float(study.best_value))),
                "params": dict(brec.get("params", study.best_trial.params if study.best_trial else {})),
                "arch": rec["arch"],
            })
            # Mirror to arch-level best_so_far.json
            _atomic_write_json(arch_root / "best_so_far.json", {
                "stage": "B",
                "value": float(brec.get("value", float(study.best_value))),
                "params": dict(brec.get("params", study.best_trial.params if study.best_trial else {})),
                "arch": rec["arch"],
            })
        elif study.best_trial is not None:
            stageB_records.append({
                "tag": tag,
                "value": float(study.best_value),
                "params": dict(study.best_trial.params),
                "arch": rec["arch"],
            })

    # Final Top-3
    final_sorted = sorted(stageB_records if stageB_records else stageA_records, key=lambda r: r["value"], reverse=True)
    top3 = final_sorted[:3]
    _atomic_write_json(out_root / "top3_architectures.json", {"top3": top3})
    print("\n=== Top-3 Architectures ===")
    for i, r in enumerate(top3, 1):
        print(f"[{i}] {r['tag']}: value={r['value']:.6f} params={r.get('params', {})} arch={r['arch']}")

    # -------- Optional refit (5-fold) for Top-K' --------
    Kp = int(args.refit_topk)
    if Kp > 0:
        refit_set = final_sorted[:Kp]
        refit_root = out_root / "refit5fold"
        refit_root.mkdir(parents=True, exist_ok=True)

        # Build base cfg for refit (5-fold, reset batch per-dataset)
        base_refit_cfg = T.Config(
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
            epochs=args.stage_b_epochs_max,
            batch_size=args.batch_size,
            lr=1e-3,
            weight_decay=0.0,
            optimizer="sgd",
            momentum=0.9,
            num_workers=args.num_workers,
            amp=True,
            k_folds=5,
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
            out_dir=str(refit_root),
            save_name="best.pt",
            print_every=50,
            pool="logsumexp",
        )

        summaries: List[Dict[str, Any]] = []
        for r in refit_set:
            tag = r["tag"]
            arch = r["arch"]
            params = r.get("params", {})
            one_root = refit_root / tag
            one_root.mkdir(parents=True, exist_ok=True)

            cfg = T.Config(**asdict(base_refit_cfg))
            cfg.pool = arch["pool"]
            cfg.num_queries = int(arch["num_queries"])
            cfg.depth = int(arch["depth"])
            cfg.num_heads = int(arch["num_heads"])

            # apply best hyperparams from Stage B if present
            cfg.optimizer = "sgd"
            cfg.lr = float(params.get("lr", cfg.lr))
            cfg.weight_decay = float(params.get("weight_decay", cfg.weight_decay))
            cfg.momentum = float(params.get("momentum", cfg.momentum))
            cfg.epochs = max(int(params.get("epochs", cfg.epochs)), int(args.stage_b_epochs_min))

            cfg.attn_dropout = float(params.get("attn_dropout", cfg.attn_dropout))
            cfg.dropout = float(params.get("dropout", cfg.dropout))

            # Run CV per dataset (reset batch size at dataset start)
            per_dataset_final: List[float] = []
            for di, ds in enumerate(datasets):
                ds_out = one_root / f"ds{di:02d}"
                ds_out.mkdir(parents=True, exist_ok=True)
                cfg.out_dir = str(ds_out)
                mean_metric = run_cv_for_dataset(ds, cfg, extractor, device, ds_out, trial=None, reset_batch_to=args.batch_size)
                per_dataset_final.append(mean_metric)

            agg_final = aggregate_scores(per_dataset_final, args.aggregate)
            one_summary = {
                "tag": tag,
                "value": float(agg_final),
                "arch": arch,
                "params": params,
                "per_dataset_means": per_dataset_final,
            }
            summaries.append(one_summary)
            _atomic_write_json(one_root / "refit_summary.json", one_summary)

        _atomic_write_json(refit_root / "refit_summary_all.json", {"results": summaries})

if __name__ == "__main__":
    main()
