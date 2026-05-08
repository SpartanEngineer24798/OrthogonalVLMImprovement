#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train a multi-bucket selector MLP with K-fold CV.
Enhanced with feature masking and iterative pruning capabilities.
- Accuracy-first target y: incorrect bucket -> 0; correct bucket -> 1 - s * norm_latency.
- Latency tiebreak strength s is configurable.
- Optional pairwise ranking loss.
- Z-score normalization per fold (default on).
- Feature masking and importance analysis when --feature_selection mask
- Saves per-fold checkpoints and metrics; aggregates CV metrics at run root.

Required CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# ----- Buckets ---------------------------------------------------------------

BUCKETS = [1.0, 2.0, 4.0, 6.0, 8.0]
BUCKET_KEYS = [f"{b:.1f}" for b in BUCKETS]


# ----- I/O -------------------------------------------------------------------

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return data


def read_list_input(list_path: str) -> Tuple[List[str], List[str]]:
    """Text file with alternating lines: collated.jsonl (odd), features.jsonl (even)."""
    with open(list_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    if len(lines) % 2 != 0:
        raise ValueError("--list_input must contain pairs of lines (collated, features).")
    return lines[0::2], lines[1::2]


# ----- Normalization ----------------------------------------------------------

def zscore_fit(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = X.mean(dim=0, keepdim=True)
    std = X.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)
    return mean, std


def zscore_apply(X: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (X - mean) / std


# ----- Feature table builders -------------------------------------------------

GEOM_META_KEYS = [
    "width",
    "height",
    "megapixels",
    "aspect_ratio",
    # "preprocess_latency_ms",
    # "sr_width",
    # "sr_height",
    # "sr_megapixels",
    # "sr_aspect_ratio",
]


def build_feature_table_single(features_jsonl: str) -> Tuple[Dict[str, Dict[str, float]], List[str]]:
    rows = load_jsonl(features_jsonl)
    name_set = set()
    for r in rows:
        name_set.update(r.get("features", {}).keys())
    name_set.update(GEOM_META_KEYS)
    feature_names = sorted(list(name_set))

    table: Dict[str, Dict[str, float]] = {}
    for r in rows:
        fid = r["image_id"]
        fdict = {k: 0.0 for k in feature_names}
        for k, v in r.get("features", {}).items():
            if k in fdict:
                fdict[k] = float(v)
        for k in GEOM_META_KEYS:
            if k in fdict:
                fdict[k] = float(r.get(k, 0.0))
        table[fid] = fdict
    return table, feature_names


def build_feature_table_multi(features_paths: List[str]) -> Tuple[Dict[str, Dict[str, float]], List[str]]:
    all_rows: List[Dict[str, Any]] = []
    name_set = set()
    for di, p in enumerate(features_paths):
        rows = load_jsonl(p)
        for r in rows:
            rr = dict(r)
            rr["image_id"] = f"{di}::{r['image_id']}"
            all_rows.append(rr)
            name_set.update(rr.get("features", {}).keys())
    name_set.update(GEOM_META_KEYS)
    feature_names = sorted(list(name_set))

    table: Dict[str, Dict[str, float]] = {}
    for r in all_rows:
        fid = r["image_id"]
        fdict = {k: 0.0 for k in feature_names}
        for k, v in r.get("features", {}).items():
            if k in fdict:
                fdict[k] = float(v)
        for k in GEOM_META_KEYS:
            if k in fdict:
                fdict[k] = float(r.get(k, 0.0))
        table[fid] = fdict
    return table, feature_names


# ----- Targets (accuracy-first) ----------------------------------------------

def _build_targets_from_rows(
    rows: List[Dict[str, Any]],
    latency_tiebreak_strength: float,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        image_id = r["image_id"]
        buckets = r.get("buckets", {})
        acc, lat = {}, {}

        for bkey in BUCKET_KEYS:
            info = buckets.get(bkey, {})
            a = info.get("acc", None)
            l = info.get("avg_latency_s", None)
            if a is not None:
                acc[bkey] = 1.0 if float(a) >= 0.5 else 0.0
            if l is not None:
                lat[bkey] = float(l)

        if lat:
            lvals = list(lat.values())
            lmin, lmax = min(lvals), max(lvals)
            denom = (lmax - lmin) if (lmax - lmin) > 1e-9 else 1.0
            norm_lat = {k: (v - lmin) / denom for k, v in lat.items()}
        else:
            norm_lat = {}

        y: List[float] = []
        s = float(latency_tiebreak_strength)
        for bkey in BUCKET_KEYS:
            if bkey in acc:
                if acc[bkey] >= 1.0:
                    y_val = 1.0 - s * float(norm_lat.get(bkey, 0.0))
                    y_val = max(0.0, min(1.0, y_val))
                else:
                    y_val = 0.0
                y.append(y_val)
            else:
                y.append(float("nan"))

        out[image_id] = {
            "targets": np.array(y, dtype=np.float32),
            "acc": acc,
            "norm_latency": norm_lat,
        }
    return out


def build_targets_single(
    collated_jsonl: str,
    *,
    latency_tiebreak_strength: float = 0.1,
) -> Dict[str, Dict[str, Any]]:
    rows = load_jsonl(collated_jsonl)
    return _build_targets_from_rows(rows, latency_tiebreak_strength)


def build_targets_multi(
    collated_paths: List[str],
    *,
    latency_tiebreak_strength: float = 0.1,
) -> Dict[str, Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    for di, p in enumerate(collated_paths):
        rows = load_jsonl(p)
        for r in rows:
            rr = dict(r)
            rr["image_id"] = f"{di}::{r['image_id']}"
            all_rows.append(rr)
    return _build_targets_from_rows(all_rows, latency_tiebreak_strength)


# ----- Model -----------------------------------------------------------------

class MLPSelector(nn.Module):
    """Input -> [hidden...] -> K buckets (logits)."""

    def __init__(self, input_dim: int, num_scales: int, hidden_layers: List[int], activation: str = "relu"):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        act = nn.ReLU if activation.lower() == "relu" else nn.ReLU
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(act(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, num_scales))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPSelectorWithMask(nn.Module):
    """MLP with learnable feature masking."""
    
    def __init__(self, input_dim: int, num_scales: int, hidden_layers: List[int], 
                 activation: str = "relu", mask_init: str = "ones"):
        super().__init__()
        # Initialize feature mask
        if mask_init == "ones":
            self.feature_logits = nn.Parameter(torch.ones(input_dim))
        elif mask_init == "zeros":
            self.feature_logits = nn.Parameter(torch.zeros(input_dim))
        else:  # random
            self.feature_logits = nn.Parameter(torch.randn(input_dim) * 0.1)
        
        # Main MLP
        self.mlp = MLPSelector(input_dim, num_scales, hidden_layers, activation)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply sigmoid gating to features
        mask = torch.sigmoid(self.feature_logits)
        x_masked = x * mask
        return self.mlp(x_masked)
    
    def get_feature_mask(self) -> torch.Tensor:
        """Get the current feature mask values."""
        return torch.sigmoid(self.feature_logits)
    
    def get_active_features(self, threshold: float = 0.1) -> torch.Tensor:
        """Get indices of features with mask value > threshold."""
        mask = self.get_feature_mask()
        return torch.where(mask > threshold)[0]


# ----- Dataset helpers -------------------------------------------------------

def make_split(keys: List[str], val_fraction: float = 0.2, seed: int = 42) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    idx = list(keys)
    rng.shuffle(idx)
    n = len(idx)
    nv = int(round(val_fraction * n))
    return idx[nv:], idx[:nv]


def make_kfold_splits(keys: List[str], n_folds: int, seed: int) -> List[Tuple[List[str], List[str]]]:
    rng = random.Random(seed)
    idx = list(keys)
    rng.shuffle(idx)
    n = len(idx)
    folds: List[Tuple[List[str], List[str]]] = []
    fold_sizes = [n // n_folds + (1 if i < (n % n_folds) else 0) for i in range(n_folds)]
    start = 0
    parts: List[List[str]] = []
    for fs in fold_sizes:
        parts.append(idx[start:start + fs])
        start += fs
    for i in range(n_folds):
        val_ids = parts[i]
        train_ids = [x for j, sl in enumerate(parts) if j != i for x in sl]
        folds.append((train_ids, val_ids))
    return folds


def tensorize_features(
    ids: List[str], feat_table: Dict[str, Dict[str, float]], feat_names: List[str]
) -> Tuple[torch.Tensor, List[str]]:
    X, keep_ids = [], []
    for i in ids:
        if i not in feat_table:
            continue
        X.append([float(feat_table[i].get(k, 0.0)) for k in feat_names])
        keep_ids.append(i)
    return torch.tensor(X, dtype=torch.float32), keep_ids


def tensorize_targets(
    ids: List[str], target_table: Dict[str, Dict[str, Any]]
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    Y, M, keep_ids = [], [], []
    for i in ids:
        t = target_table.get(i)
        if t is None:
            continue
        y = t["targets"]
        mask = ~np.isnan(y)
        y = np.nan_to_num(y, nan=0.0)
        Y.append(y.tolist())
        M.append(mask.astype(np.float32).tolist())
        keep_ids.append(i)
    return torch.tensor(Y, dtype=torch.float32), torch.tensor(M, dtype=torch.float32), keep_ids


# ----- Losses ----------------------------------------------------------------

def bce_masked_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom


def pairwise_ranking_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    B, _ = logits.shape
    total = logits.new_tensor(0.0)
    count = 0
    for b in range(B):
        valid = mask[b].bool()
        if valid.sum() < 2:
            continue
        t = targets[b][valid]
        g = logits[b][valid]
        t_i, t_j = t.unsqueeze(1), t.unsqueeze(0)
        g_i, g_j = g.unsqueeze(1), g.unsqueeze(0)
        cond = (t_i - t_j) > 1e-4
        if cond.any():
            diff = g_i - g_j
            loss_ij = (margin - diff).clamp_min(0.0)
            total = total + loss_ij[cond].mean()
            count += 1
    return total / count if count > 0 else logits.new_tensor(0.0)


# ----- Evaluation ------------------------------------------------------------

def evaluate(
    model: nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    M: torch.Tensor,
    *,
    device: str = "cpu",
    latency_tiebreak_strength: float = 0.1,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device))
        masked_preds = logits.clone()
        masked_preds[M == 0] = -1e9
        chosen = masked_preds.argmax(dim=1)

        masked_t = Y.clone()
        masked_t[M == 0] = -1e9
        oracle = masked_t.argmax(dim=1)

        valid_rows = (M.sum(dim=1) > 0)
        acc_vs_oracle = (
            (chosen[valid_rows] == oracle[valid_rows]).float().mean().item()
            if valid_rows.any() else 0.0
        )

        chosen_y = Y[torch.arange(Y.shape[0]), chosen]
        oracle_y = Y[torch.arange(Y.shape[0]), oracle]
        regret = (
            (oracle_y[valid_rows] - chosen_y[valid_rows]).mean().item()
            if valid_rows.any() else 0.0
        )

        bce = bce_masked_with_logits(logits, Y.to(device), M.to(device)).item()

        correct_mask = (Y > 0.0) & (M > 0.0)
        any_correct = correct_mask.any(dim=1)
        chosen_is_correct = torch.zeros_like(any_correct, dtype=torch.float32)
        if any_correct.any():
            chosen_correct_flags = correct_mask[torch.arange(Y.shape[0]), chosen]
            chosen_is_correct = chosen_correct_flags.float()
        val_correct_rate = (
            chosen_is_correct[any_correct].mean().item() if any_correct.any() else 0.0
        )

        s = max(1e-8, float(latency_tiebreak_strength))
        norm_lat_from_y = (1.0 - Y).clamp_min(0.0) / s
        norm_lat_from_y = norm_lat_from_y.clamp(0.0, 1.0)
        big = torch.full_like(norm_lat_from_y, 1e9)
        masked_norm_lat = torch.where(correct_mask, norm_lat_from_y, big)
        min_correct_norm_lat, _ = masked_norm_lat.min(dim=1)

        chosen_norm_lat = norm_lat_from_y[torch.arange(Y.shape[0]), chosen]
        is_ok = (chosen_is_correct > 0.5)
        latency_over_min = chosen_norm_lat[is_ok] - min_correct_norm_lat[is_ok]
        val_latency_over_min_correct = latency_over_min.mean().item() if is_ok.any() else 0.0

        return {
            "val_correct_rate": val_correct_rate,
            "val_latency_over_min_correct": val_latency_over_min_correct,
            "val_acc_vs_oracle": acc_vs_oracle,
            "val_regret": regret,
            "val_bce": bce,
        }


# ----- Feature Importance Analysis -------------------------------------------

def compute_gradient_importance(
    model: nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    M: torch.Tensor,
    device: str = "cpu"
) -> torch.Tensor:
    """Compute feature importance using gradients."""
    model.eval()
    X = X.to(device).requires_grad_(True)
    Y = Y.to(device)
    M = M.to(device)
    
    # Forward pass
    logits = model(X)
    loss = bce_masked_with_logits(logits, Y, M)
    
    # Backward to get gradients w.r.t. inputs
    grads = torch.autograd.grad(outputs=loss, inputs=X, retain_graph=True)[0]
    
    # Importance = mean absolute gradient
    importance = grads.abs().mean(dim=0)
    
    return importance.cpu()


def iterative_pruning(
    model_class: type,
    model_kwargs: dict,
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    M_train: torch.Tensor,
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    M_val: torch.Tensor,
    feature_names: List[str],
    device: str,
    max_accuracy_drop: float = 0.03,
    epochs_per_prune: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    latency_tiebreak_strength: float = 0.1,
    ranking_weight: float = 0.5,
) -> Dict[str, Any]:
    """Perform iterative pruning to find minimal feature set."""
    
    active_features = list(range(len(feature_names)))
    pruning_history = []
    
    # Get baseline performance with all features
    print("Training baseline model with all features...")
    model = model_class(**model_kwargs).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Train baseline
    for epoch in range(epochs_per_prune):
        model.train()
        idx = torch.randperm(X_train.shape[0])
        for s_idx in range(0, X_train.shape[0], batch_size):
            e_idx = min(X_train.shape[0], s_idx + batch_size)
            xb = X_train[idx[s_idx:e_idx], :].to(device)
            yb = Y_train[idx[s_idx:e_idx]].to(device)
            mb = M_train[idx[s_idx:e_idx]].to(device)
            
            opt.zero_grad()
            logits = model(xb)
            loss_bce = bce_masked_with_logits(logits, yb, mb)
            loss_rank = pairwise_ranking_loss(logits, yb, mb) * ranking_weight
            loss = loss_bce + loss_rank
            loss.backward()
            opt.step()
    
    baseline_metrics = evaluate(model, X_val, Y_val, M_val, device=device, 
                                latency_tiebreak_strength=latency_tiebreak_strength)
    baseline_correct_rate = baseline_metrics["val_correct_rate"]
    
    pruning_history.append({
        "n_features": len(active_features),
        "features": [feature_names[i] for i in active_features],
        "metrics": baseline_metrics
    })
    
    print(f"Baseline correct rate: {baseline_correct_rate:.4f}")
    
    # Iterative pruning
    while len(active_features) > 1:
        print(f"\nPruning iteration - current features: {len(active_features)}")
        
        # Compute importance scores for active features
        X_train_active = X_train[:, active_features]
        X_val_active = X_val[:, active_features]
        
        importance = compute_gradient_importance(
            model, X_train_active, Y_train, M_train, device
        )
        
        # Find least important feature
        min_idx = importance.argmin().item()
        remove_feature_idx = active_features[min_idx]
        
        # Try removing this feature
        candidate_features = [f for f in active_features if f != remove_feature_idx]
        X_train_candidate = X_train[:, candidate_features]
        X_val_candidate = X_val[:, candidate_features]
        
        # Train new model without this feature
        candidate_kwargs = dict(model_kwargs)
        candidate_kwargs["input_dim"] = len(candidate_features)
        candidate_model = model_class(**candidate_kwargs).to(device)
        candidate_opt = optim.AdamW(candidate_model.parameters(), lr=lr, weight_decay=1e-4)
        
        for epoch in range(epochs_per_prune):
            candidate_model.train()
            idx = torch.randperm(X_train.shape[0])
            for s_idx in range(0, X_train.shape[0], batch_size):
                e_idx = min(X_train.shape[0], s_idx + batch_size)
                xb = X_train_candidate[idx[s_idx:e_idx]].to(device)
                yb = Y_train[idx[s_idx:e_idx]].to(device)
                mb = M_train[idx[s_idx:e_idx]].to(device)
                
                candidate_opt.zero_grad()
                logits = candidate_model(xb)
                loss_bce = bce_masked_with_logits(logits, yb, mb)
                loss_rank = pairwise_ranking_loss(logits, yb, mb) * ranking_weight
                loss = loss_bce + loss_rank
                loss.backward()
                candidate_opt.step()
        
        # Evaluate candidate
        candidate_metrics = evaluate(
            candidate_model, X_val_candidate, Y_val, M_val,
            device=device, latency_tiebreak_strength=latency_tiebreak_strength
        )
        candidate_correct_rate = candidate_metrics["val_correct_rate"]
        
        # Check if accuracy drop is acceptable
        accuracy_drop = baseline_correct_rate - candidate_correct_rate
        
        print(f"  Removed: {feature_names[remove_feature_idx]}")
        print(f"  New correct rate: {candidate_correct_rate:.4f} (drop: {accuracy_drop:.4f})")
        
        if accuracy_drop > max_accuracy_drop:
            print(f"  Accuracy drop exceeds threshold, stopping pruning.")
            break
        
        # Accept the pruning
        active_features = candidate_features
        model = candidate_model
        model_kwargs = candidate_kwargs
        
        pruning_history.append({
            "n_features": len(active_features),
            "removed_feature": feature_names[remove_feature_idx],
            "features": [feature_names[i] for i in active_features],
            "metrics": candidate_metrics,
            "accuracy_drop": accuracy_drop
        })
    
    return {
        "final_features": [feature_names[i] for i in active_features],
        "final_feature_indices": active_features,
        "pruning_history": pruning_history,
        "baseline_correct_rate": baseline_correct_rate,
        "final_correct_rate": pruning_history[-1]["metrics"]["val_correct_rate"]
    }


# ----- Permutation importance (optional) -------------------------------------

def permutation_importance(
    model: nn.Module,
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    M_val: torch.Tensor,
    feat_names: List[str],
    *,
    device: str = "cpu",
    repeats: int = 3,
    latency_tiebreak_strength: float = 0.1,
) -> List[Dict[str, Any]]:
    base = evaluate(
        model, X_val, Y_val, M_val, device=device,
        latency_tiebreak_strength=latency_tiebreak_strength
    )
    base_correct = base["val_correct_rate"]
    base_latency = base["val_latency_over_min_correct"]

    rng = np.random.default_rng(123)
    X_np = X_val.cpu().numpy()
    importances: List[Dict[str, Any]] = []

    for j, name in enumerate(feat_names):
        correct_drops, latency_incs = [], []
        for _ in range(repeats):
            Xp = X_np.copy()
            rng.shuffle(Xp[:, j])
            Xp_t = torch.from_numpy(Xp).to(X_val)
            m = evaluate(
                model, Xp_t.to(device), Y_val.to(device), M_val.to(device),
                device=device, latency_tiebreak_strength=latency_tiebreak_strength
            )
            correct_drops.append(max(0.0, base_correct - m["val_correct_rate"]))
            latency_incs.append(max(0.0, m["val_latency_over_min_correct"] - base_latency))

        importances.append({
            "feature": name,
            "correct_rate_drop_mean": float(np.mean(correct_drops)),
            "correct_rate_drop_std": float(np.std(correct_drops)),
            "latency_over_inc_mean": float(np.mean(latency_incs)),
            "latency_over_inc_std": float(np.std(latency_incs)),
        })

    importances.sort(
        key=lambda r: (-r["correct_rate_drop_mean"], -r["latency_over_inc_mean"])
    )
    return importances


def _aggregate_importances(importances_list: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    agg: Dict[str, Dict[str, List[float]]] = {}
    for pimps in importances_list:
        for r in pimps:
            f = r["feature"]
            agg.setdefault(f, {"correct_rate_drop_mean": [], "latency_over_inc_mean": []})
            agg[f]["correct_rate_drop_mean"].append(r["correct_rate_drop_mean"])
            agg[f]["latency_over_inc_mean"].append(r["latency_over_inc_mean"])

    out: List[Dict[str, Any]] = []
    for f, vals in agg.items():
        cr = vals["correct_rate_drop_mean"]
        lo = vals["latency_over_inc_mean"]
        out.append({
            "feature": f,
            "correct_rate_drop_mean": float(np.mean(cr)),
            "correct_rate_drop_std": float(np.std(cr)),
            "latency_over_inc_mean": float(np.mean(lo)),
            "latency_over_inc_std": float(np.std(lo)),
        })

    out.sort(key=lambda r: (-r["correct_rate_drop_mean"], -r["latency_over_inc_mean"]))
    return out


def _save_importances_csv_png(run_dir: str, agg_importances: List[Dict[str, Any]], top_k_plot: int = 30) -> None:
    csv_path = Path(run_dir) / "cv_permutation_importance.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("feature,correct_rate_drop_mean,correct_rate_drop_std,latency_over_inc_mean,latency_over_inc_std\n")
        for r in agg_importances:
            f.write(
                f"{r['feature']},{r['correct_rate_drop_mean']},{r['correct_rate_drop_std']},"
                f"{r['latency_over_inc_mean']},{r['latency_over_inc_std']}\n"
            )

    feats = [r["feature"] for r in agg_importances[:top_k_plot]]
    vals = [r["correct_rate_drop_mean"] for r in agg_importances[:top_k_plot]]
    if feats and vals:
        plt.figure(figsize=(10, max(4, 0.25 * len(feats))), dpi=150)
        y = np.arange(len(feats))
        plt.barh(y, vals)
        plt.yticks(y, feats)
        plt.gca().invert_yaxis()
        plt.xlabel("Drop in validation correct-rate when permuted (higher = more important)")
        plt.title("Permutation Importance — Top Features")
        plt.tight_layout()
        plt.savefig(Path(run_dir) / "cv_permutation_importance.png")
        plt.close()


# ----- Main ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    # Inputs
    ap.add_argument("--collated_jsonl", type=str, default=None)
    ap.add_argument("--features_jsonl", type=str, default=None)
    ap.add_argument("--list_input", type=str, default=None)
    # Training / outputs
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--mlp_layers", type=str, default=None, help="Comma-separated (e.g., '128,64') or '' for linear.")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--val_fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ranking_weight", type=float, default=0.5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--include_features", type=str, default=None)
    ap.add_argument("--normalize", action="store_true", default=True)
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    ap.add_argument("--latency_tiebreak_strength", type=float, default=0.1)
    ap.add_argument("--run_tag", type=str, default=None)
    ap.add_argument("--compute_perm_importance", action="store_true")
    # CV
    ap.add_argument("--n_folds", type=int, default=5)
    # Early stopping
    ap.add_argument("--early_stop_metric", type=str, default="val_correct_rate")
    ap.add_argument("--early_stop_mode", type=str, choices=["max", "min"], default="max")
    ap.add_argument("--early_stop_patience", type=int, default=5)
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    # Feature selection
    ap.add_argument("--feature_selection", type=str, choices=["none", "mask"], default="none",
                    help="Feature selection method: none (standard), mask (learnable masking)")
    ap.add_argument("--mask_init", type=str, choices=["ones", "zeros", "random"], default="ones",
                    help="Initialization for feature masks")
    ap.add_argument("--pruning_accuracy_drop", type=float, default=0.03,
                    help="Maximum accuracy drop allowed during pruning")
    ap.add_argument("--pruning_epochs", type=int, default=10,
                    help="Epochs to train between pruning steps")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training.")
    if not str(args.device).startswith("cuda"):
        raise RuntimeError(f"--device must be a CUDA device (got '{args.device}').")

    # Load inputs (single or multi)
    use_multi = args.list_input is not None
    if use_multi:
        collated_paths, features_paths = read_list_input(args.list_input)
        feat_table, all_feat_names = build_feature_table_multi(features_paths)
        targets = build_targets_multi(
            collated_paths,
            latency_tiebreak_strength=args.latency_tiebreak_strength,
        )
    else:
        if args.collated_jsonl is None or args.features_jsonl is None:
            raise ValueError("Provide either --list_input or both --collated_jsonl and --features_jsonl.")
        feat_table, all_feat_names = build_feature_table_single(args.features_jsonl)
        targets = build_targets_single(
            args.collated_jsonl,
            latency_tiebreak_strength=args.latency_tiebreak_strength,
        )

    # Feature selection (optional)
    include_list = None
    if args.include_features:
        if args.include_features.startswith("@"):
            path = args.include_features[1:]
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            include_list = [s.strip() for s in raw.replace(",", "\n").splitlines() if s.strip()]
        else:
            include_list = [s.strip() for s in args.include_features.split(",") if s.strip()]
    feat_names = [n for n in all_feat_names if (include_list is None or n in include_list)]

    # Align IDs present in both
    ids_all = sorted(set(feat_table.keys()) & set(targets.keys()))
    if not ids_all:
        raise RuntimeError("No overlapping image_ids between features and collated data.")

    # Create run dir
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_tag.strip() if args.run_tag else f"run_{ts_str}_{args.seed}"
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=False)

    # Choose model class based on feature selection
    if args.feature_selection == "mask":
        model_class = MLPSelectorWithMask
        print("Using MLPSelector with learnable feature masking")
    else:
        model_class = MLPSelector
        print("Using standard MLPSelector")

    # Splits
    if args.n_folds and args.n_folds > 1:
        splits = make_kfold_splits(ids_all, n_folds=args.n_folds, seed=args.seed)
    else:
        tr, va = make_split(ids_all, val_fraction=args.val_fraction, seed=args.seed)
        splits = [(tr, va)]

    # Parse MLP hidden layers
    def parse_layers(s: str | None, default_hidden: int) -> List[int]:
        if s is None:
            return [default_hidden, default_hidden] if default_hidden > 0 else []
        s = s.strip()
        if len(s) == 0:
            return []
        if s.startswith("@"):
            path = s[1:]
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            tokens = [t.strip() for t in raw.replace(",", "\n").splitlines() if t.strip()]
        else:
            tokens = [t.strip() for t in s.split(",") if t.strip()]
        layers: List[int] = []
        for t in tokens:
            try:
                v = int(t)
                if v > 0:
                    layers.append(v)
            except ValueError:
                pass
        return layers

    mlp_layers = parse_layers(args.mlp_layers, args.hidden)

    # Train per fold
    fold_metrics: List[Dict[str, float]] = []
    per_fold_importances: List[List[Dict[str, Any]]] = []
    per_fold_gradient_importances: List[np.ndarray] = []
    per_fold_mask_importances: List[np.ndarray] = [] if args.feature_selection == "mask" else []
    pruning_results = None

    # If using iterative pruning, do it on first fold only
    if args.feature_selection == "mask" and args.n_folds > 1:
        print("\nPerforming iterative pruning on first fold...")
        train_ids, val_ids = splits[0]
        
        X_train, train_ids = tensorize_features(train_ids, feat_table, feat_names)
        Y_train, M_train, train_ids = tensorize_targets(train_ids, targets)
        X_val, val_ids = tensorize_features(val_ids, feat_table, feat_names)
        Y_val, M_val, val_ids = tensorize_targets(val_ids, targets)
        
        # Normalize if requested
        if args.normalize:
            mu, sigma = zscore_fit(X_train)
            X_train_n = zscore_apply(X_train, mu, sigma)
            X_val_n = zscore_apply(X_val, mu, sigma)
        else:
            X_train_n, X_val_n = X_train, X_val
        
        # Run pruning
        pruning_results = iterative_pruning(
            MLPSelector,  # Use standard MLP for pruning
            {
                "input_dim": len(feat_names),
                "num_scales": len(BUCKETS),
                "hidden_layers": mlp_layers,
                "activation": "relu"
            },
            X_train_n, Y_train, M_train,
            X_val_n, Y_val, M_val,
            feat_names,
            args.device,
            max_accuracy_drop=args.pruning_accuracy_drop,
            epochs_per_prune=args.pruning_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            latency_tiebreak_strength=args.latency_tiebreak_strength,
            ranking_weight=args.ranking_weight,
        )
        
        # Save pruning results
        with open(Path(run_dir) / "pruning_results.json", "w") as f:
            json.dump(pruning_results, f, indent=2)
        
        print(f"\nPruning complete! Final features: {len(pruning_results['final_features'])}")
        print(f"Features retained: {pruning_results['final_features']}")

    for fold_idx, (train_ids, val_ids) in enumerate(splits, start=1):
        print(f"[Fold {fold_idx}/{len(splits)}] Preparing tensors...")
        fold_dir = Path(run_dir) / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=False)

        X_train, train_ids = tensorize_features(train_ids, feat_table, feat_names)
        Y_train, M_train, train_ids = tensorize_targets(train_ids, targets)
        X_val, val_ids = tensorize_features(val_ids, feat_table, feat_names)
        Y_val, M_val, val_ids = tensorize_targets(val_ids, targets)

        in_dim = X_train.shape[1]
        num_scales = len(BUCKETS)

        scaler = None
        if args.normalize:
            mu, sigma = zscore_fit(X_train)
            X_train_n = zscore_apply(X_train, mu, sigma)
            X_val_n = zscore_apply(X_val, mu, sigma)
            scaler = {"mean": mu.cpu().numpy().tolist(), "std": sigma.cpu().numpy().tolist()}
        else:
            X_train_n, X_val_n = X_train, X_val

        # Model initialization
        model_kwargs = {
            "input_dim": in_dim,
            "num_scales": num_scales,
            "hidden_layers": mlp_layers,
            "activation": "relu"
        }
        
        if args.feature_selection == "mask":
            model_kwargs["mask_init"] = args.mask_init
            
        model = model_class(**model_kwargs).to(args.device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Fold {fold_idx}] MLP: input_dim={in_dim} -> {mlp_layers} -> {num_scales} (params: {n_params:,})")

        opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        monitor_key = args.early_stop_metric
        mode_max = (args.early_stop_mode == "max")
        min_delta = float(args.early_stop_min_delta)
        patience = int(args.early_stop_patience)
        best_score = None
        best_epoch = 0
        no_improve = 0
        best_state = None
        best_val_metrics = None

        def improved(curr: float, best_val: float) -> bool:
            return (curr > best_val + min_delta) if mode_max else (curr < best_val - min_delta)

        if scaler is not None:
            try:
                np.savez(
                    fold_dir / "scaler.npz",
                    mean=np.array(scaler["mean"], dtype=np.float32),
                    std=np.array(scaler["std"], dtype=np.float32),
                )
                with open(fold_dir / "scaler.json", "w", encoding="utf-8") as f:
                    json.dump(scaler, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

        loss_points: List[float] = []
        log_rows: List[Dict[str, Any]] = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            idx = torch.randperm(X_train_n.shape[0])
            Xb = X_train_n[idx].to(args.device)
            Yb = Y_train[idx].to(args.device)
            Mb = M_train[idx].to(args.device)
            n = Xb.shape[0]
            bs = args.batch_size
            total_loss = 0.0

            for s_idx in range(0, n, bs):
                e_idx = min(n, s_idx + bs)
                xb = Xb[s_idx:e_idx]
                yb = Yb[s_idx:e_idx]
                mb = Mb[s_idx:e_idx]
                opt.zero_grad()
                logits = model(xb)
                loss_bce = bce_masked_with_logits(logits, yb, mb)
                loss_rank = pairwise_ranking_loss(logits, yb, mb) * args.ranking_weight
                loss = loss_bce + loss_rank
                loss.backward()
                opt.step()
                total_loss += loss.item() * (e_idx - s_idx)

            total_loss /= max(1, n)
            loss_points.append(total_loss)

            metrics = evaluate(
                model,
                X_val_n.to(args.device),
                Y_val.to(args.device),
                M_val.to(args.device),
                device=args.device,
                latency_tiebreak_strength=args.latency_tiebreak_strength,
            )
            row = {"epoch": epoch, "train_loss": total_loss, **metrics}
            log_rows.append(row)

            current = float(metrics.get(monitor_key, 0.0))
            if best_score is None or improved(current, best_score):
                best_score = current
                best_epoch = epoch
                no_improve = 0
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                best_val_metrics = dict(metrics)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"[Fold {fold_idx}] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                    break

        ts_ck = datetime.now().strftime("%Y%m%d_%H%M%S")
        ckpt_last = fold_dir / f"model_{ts_ck}.pt"
        torch.save(model.state_dict(), ckpt_last)

        if best_state is not None:
            model.load_state_dict(best_state)
            ckpt_best = fold_dir / "ckpt_best.pt"
            torch.save(model.state_dict(), ckpt_best)
            best_blob = dict(best_val_metrics or {})
            best_blob["best_epoch"] = int(best_epoch)
            best_blob["early_stopped"] = True
            with open(fold_dir / "best_val_metrics.json", "w", encoding="utf-8") as f:
                json.dump(best_blob, f, ensure_ascii=False, indent=2)

        with open(fold_dir / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(log_rows, f, ensure_ascii=False, indent=2)

        try:
            plt.figure(figsize=(6, 4), dpi=150)
            plt.plot(range(1, len(loss_points) + 1), loss_points, marker="o")
            plt.xlabel("Epoch")
            plt.ylabel("Training Loss (BCE + ranking)")
            plt.title(f"Fold {fold_idx} Loss")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(fold_dir / "loss_curve.png")
            plt.close()
        except Exception:
            pass

        train_metrics = evaluate(
            model,
            (zscore_apply(X_train, torch.tensor(scaler["mean"]), torch.tensor(scaler["std"]))
             if scaler is not None else X_train).to(args.device),
            Y_train.to(args.device),
            M_train.to(args.device),
            device=args.device,
            latency_tiebreak_strength=args.latency_tiebreak_strength,
        )
        with open(fold_dir / "train_metrics.json", "w", encoding="utf-8") as f:
            json.dump(train_metrics, f, ensure_ascii=False, indent=2)

        val_metrics = evaluate(
            model,
            (zscore_apply(X_val, torch.tensor(scaler["mean"]), torch.tensor(scaler["std"]))
             if scaler is not None else X_val).to(args.device),
            Y_val.to(args.device),
            M_val.to(args.device),
            device=args.device,
            latency_tiebreak_strength=args.latency_tiebreak_strength,
        )
        if best_state is not None:
            val_metrics_out = dict(val_metrics)
            val_metrics_out["best_epoch"] = int(best_epoch)
            val_metrics_out["early_stopped"] = True
        else:
            val_metrics_out = val_metrics
        with open(fold_dir / "val_metrics.json", "w", encoding="utf-8") as f:
            json.dump(val_metrics_out, f, ensure_ascii=False, indent=2)

        fold_metrics.append(val_metrics)
        
        # Compute gradient-based importance
        grad_importance = compute_gradient_importance(
            model,
            (zscore_apply(X_val, torch.tensor(scaler["mean"]), torch.tensor(scaler["std"]))
             if scaler is not None else X_val),
            Y_val, M_val,
            device=args.device
        )
        per_fold_gradient_importances.append(grad_importance.numpy())
        
        # If using masking, save mask values
        if args.feature_selection == "mask":
            mask_values = model.get_feature_mask().cpu().numpy()
            per_fold_mask_importances.append(mask_values)
            
            # Save mask visualization
            plt.figure(figsize=(12, 6), dpi=150)
            sorted_idx = np.argsort(mask_values)[::-1]
            plt.bar(range(len(mask_values)), mask_values[sorted_idx])
            plt.xlabel("Feature (sorted by mask value)")
            plt.ylabel("Mask Value")
            plt.title(f"Feature Mask Values (Fold {fold_idx})")
            plt.axhline(y=0.1, color='r', linestyle='--', label='Threshold=0.1')
            plt.legend()
            plt.tight_layout()
            plt.savefig(fold_dir / "feature_mask_values.png")
            plt.close()

        if args.compute_perm_importance:
            pimps = permutation_importance(
                model,
                (zscore_apply(X_val, torch.tensor(scaler["mean"]), torch.tensor(scaler["std"]))
                 if scaler is not None else X_val).to(args.device),
                Y_val.to(args.device),
                M_val.to(args.device),
                feat_names,
                device=args.device,
                repeats=3,
                latency_tiebreak_strength=args.latency_tiebreak_strength,
            )
            with open(fold_dir / "permutation_importance.json", "w", encoding="utf-8") as f:
                json.dump(pimps, f, ensure_ascii=False, indent=2)
            per_fold_importances.append(pimps)

    # CV metrics summary
    def _agg(key: str) -> Tuple[float, float]:
        vals = [m.get(key, 0.0) for m in fold_metrics]
        mean = float(np.mean(vals)) if vals else 0.0
        std = float(np.std(vals)) if len(vals) > 1 else 0.0
        return mean, std

    cv_summary = {
        "n_folds": len(splits),
        "val_correct_rate_mean": _agg("val_correct_rate")[0],
        "val_correct_rate_std": _agg("val_correct_rate")[1],
        "val_latency_over_min_correct_mean": _agg("val_latency_over_min_correct")[0],
        "val_latency_over_min_correct_std": _agg("val_latency_over_min_correct")[1],
        "val_acc_vs_oracle_mean": _agg("val_acc_vs_oracle")[0],
        "val_acc_vs_oracle_std": _agg("val_acc_vs_oracle")[1],
        "val_regret_mean": _agg("val_regret")[0],
        "val_regret_std": _agg("val_regret")[1],
        "val_bce_mean": _agg("val_bce")[0],
        "val_bce_std": _agg("val_bce")[1],
    }
    with open(Path(run_dir) / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, ensure_ascii=False, indent=2)
    print("CV summary:", json.dumps(cv_summary))

    # Aggregate gradient importance across folds
    if per_fold_gradient_importances:
        mean_grad_importance = np.mean(per_fold_gradient_importances, axis=0)
        std_grad_importance = np.std(per_fold_gradient_importances, axis=0)
        
        # Normalize to 0-100 scale
        if mean_grad_importance.max() > 0:
            normalized_importance = (mean_grad_importance / mean_grad_importance.max()) * 100
        else:
            normalized_importance = mean_grad_importance
        
        # Create ranking
        grad_ranking = sorted(
            [(feat_names[i], normalized_importance[i], std_grad_importance[i]) 
             for i in range(len(feat_names))],
            key=lambda x: x[1], reverse=True
        )
        
        # Save gradient importance
        with open(Path(run_dir) / "gradient_importance.json", "w") as f:
            json.dump({
                "ranking": grad_ranking,
                "mean_values": mean_grad_importance.tolist(),
                "std_values": std_grad_importance.tolist()
            }, f, indent=2)
        
        # Visualize
        plt.figure(figsize=(12, 8), dpi=150)
        top_k = min(20, len(grad_ranking))
        features = [x[0] for x in grad_ranking[:top_k]]
        scores = [x[1] for x in grad_ranking[:top_k]]
        errors = [x[2] for x in grad_ranking[:top_k]]
        
        y_pos = np.arange(len(features))
        plt.barh(y_pos, scores, xerr=errors, alpha=0.7, color='skyblue')
        plt.yticks(y_pos, features)
        plt.xlabel('Gradient-based Importance Score (0-100)')
        plt.title(f'MLP Gradient Feature Importance (Top {top_k})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(Path(run_dir) / 'gradient_importance.png')
        plt.close()
        
        print("\nTop 10 features by gradient importance:")
        for i, (feat, score, std) in enumerate(grad_ranking[:10], 1):
            print(f"{i:2d}. {feat:<30} Score: {score:>6.2f} ± {std:>5.2f}")

    # Aggregate mask importance if using masking
    if args.feature_selection == "mask" and per_fold_mask_importances:
        mean_mask_values = np.mean(per_fold_mask_importances, axis=0)
        
        # Create ranking based on mask values
        mask_ranking = sorted(
            [(feat_names[i], mean_mask_values[i]) for i in range(len(feat_names))],
            key=lambda x: x[1], reverse=True
        )
        
        with open(Path(run_dir) / "mask_importance.json", "w") as f:
            json.dump({
                "ranking": mask_ranking,
                "active_features": [feat for feat, val in mask_ranking if val > 0.1]
            }, f, indent=2)
        
        print(f"\nFeatures with mask value > 0.1: {sum(1 for _, val in mask_ranking if val > 0.1)}")

    # Aggregate permutation importance (if any)
    if args.compute_perm_importance and per_fold_importances:
        agg_importances = _aggregate_importances(per_fold_importances)
        with open(Path(run_dir) / "cv_permutation_importance.json", "w", encoding="utf-8") as f:
            json.dump(agg_importances, f, ensure_ascii=False, indent=2)
        _save_importances_csv_png(run_dir, agg_importances, top_k_plot=30)


if __name__ == "__main__":
    main()