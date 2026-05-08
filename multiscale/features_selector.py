#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Feature selection using regularization (LASSO) and tree-based methods (Random Forest).
Provides interpretable importance scores and handles multi-output classification.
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
import pandas as pd
import seaborn as sns
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, MultiTaskLassoCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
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


# ----- Feature table builders -------------------------------------------------

GEOM_META_KEYS = [
    "width", "height", "megapixels", "aspect_ratio", "preprocess_latency_ms",
    "sr_width", "sr_height", "sr_megapixels", "sr_aspect_ratio",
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


# ----- Targets -----------------------------------------------

def build_targets_single(collated_jsonl: str) -> Dict[str, Dict[str, Any]]:
    """Build binary targets for each bucket (correct/incorrect)."""
    rows = load_jsonl(collated_jsonl)
    out: Dict[str, Dict[str, Any]] = {}
    
    for r in rows:
        image_id = r["image_id"]
        buckets = r.get("buckets", {})
        
        # Binary targets for each bucket
        targets = []
        for bkey in BUCKET_KEYS:
            info = buckets.get(bkey, {})
            acc = info.get("acc", None)
            if acc is not None:
                targets.append(1 if float(acc) >= 0.5 else 0)
            else:
                targets.append(-1)  # Missing
        
        out[image_id] = {
            "binary_targets": np.array(targets, dtype=np.int32),
            "raw_buckets": buckets
        }
    
    return out


# ----- LASSO-based Feature Selection -----------------------------------------

def lasso_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    alpha_range: List[float] = None,
    cv_folds: int = 3
) -> Dict[str, Any]:
    """
    Use LASSO regression for feature selection on multi-output problem.
    Returns importance scores based on coefficient magnitudes.
    """
    
    # Handle missing values
    mask_train = (y_train >= 0)
    mask_val = (y_val >= 0)
    
    if alpha_range is None:
        alpha_range = np.logspace(-4, 1, 50)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Store coefficients for each output
    all_coefs = []
    all_scores = []
    
    # For each bucket, train a LASSO model
    for bucket_idx in range(y_train.shape[1]):
        # Get samples with valid labels for this bucket
        valid_train = mask_train[:, bucket_idx]
        valid_val = mask_val[:, bucket_idx]
        
        if valid_train.sum() < 5 or valid_val.sum() < 2:
            continue
            
        X_b_train = X_train_scaled[valid_train]
        y_b_train = y_train[valid_train, bucket_idx]
        X_b_val = X_val_scaled[valid_val]
        y_b_val = y_val[valid_val, bucket_idx]
        
        # Train LASSO with cross-validation for alpha selection
        best_alpha = None
        best_score = -np.inf
        best_coef = None
        
        for alpha in alpha_range:
            model = LogisticRegression(
                penalty='l1', 
                solver='liblinear',
                C=1.0/alpha,  # sklearn uses C = 1/alpha
                max_iter=1000,
                random_state=42
            )
            
            try:
                model.fit(X_b_train, y_b_train)
                score = model.score(X_b_val, y_b_val)
                
                if score > best_score:
                    best_score = score
                    best_alpha = alpha
                    best_coef = model.coef_[0]
            except:
                continue
        
        if best_coef is not None:
            all_coefs.append(best_coef)
            all_scores.append(best_score)
    
    if not all_coefs:
        return {
            "importance_scores": {name: 0.0 for name in feature_names},
            "selected_features": [],
            "model_scores": []
        }
    
    # Aggregate coefficients across buckets
    coef_matrix = np.array(all_coefs)
    
    # Feature importance = mean absolute coefficient across buckets
    mean_abs_coef = np.mean(np.abs(coef_matrix), axis=0)
    
    # Normalize to 0-100 scale
    if mean_abs_coef.max() > 0:
        importance_scores = (mean_abs_coef / mean_abs_coef.max()) * 100
    else:
        importance_scores = mean_abs_coef
    
    # Create importance dictionary
    importance_dict = {
        feature_names[i]: float(importance_scores[i]) 
        for i in range(len(feature_names))
    }
    
    # Selected features (non-zero coefficients)
    selected_mask = mean_abs_coef > 1e-6
    selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_mask[i]]
    
    return {
        "importance_scores": importance_dict,
        "selected_features": selected_features,
        "model_scores": all_scores,
        "coefficient_matrix": coef_matrix,
        "mean_abs_coefficients": mean_abs_coef
    }


# ----- Random Forest Feature Selection ---------------------------------------

def random_forest_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    n_estimators: int = 100,
    max_depth: int = None,
    min_samples_split: int = 5
) -> Dict[str, Any]:
    """
    Use Random Forest for feature importance on multi-output problem.
    Returns importance scores based on mean decrease in impurity.
    """
    
    # Handle missing values
    mask_train = (y_train >= 0)
    mask_val = (y_val >= 0)
    
    # Store importance scores for each output
    all_importances = []
    all_scores = []
    
    # For each bucket, train a Random Forest
    for bucket_idx in range(y_train.shape[1]):
        valid_train = mask_train[:, bucket_idx]
        valid_val = mask_val[:, bucket_idx]
        
        if valid_train.sum() < 5 or valid_val.sum() < 2:
            continue
            
        X_b_train = X_train[valid_train]
        y_b_train = y_train[valid_train, bucket_idx]
        X_b_val = X_val[valid_val]
        y_b_val = y_val[valid_val, bucket_idx]
        
        # Train Random Forest
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            n_jobs=-1
        )
        
        rf.fit(X_b_train, y_b_train)
        score = rf.score(X_b_val, y_b_val)
        
        all_importances.append(rf.feature_importances_)
        all_scores.append(score)
    
    if not all_importances:
        return {
            "importance_scores": {name: 0.0 for name in feature_names},
            "model_scores": []
        }
    
    # Aggregate importances across buckets
    importance_matrix = np.array(all_importances)
    mean_importance = np.mean(importance_matrix, axis=0)
    
    # Normalize to 0-100 scale
    if mean_importance.max() > 0:
        importance_scores = (mean_importance / mean_importance.max()) * 100
    else:
        importance_scores = mean_importance
    
    # Create importance dictionary
    importance_dict = {
        feature_names[i]: float(importance_scores[i]) 
        for i in range(len(feature_names))
    }
    
    # Get feature importance ranking
    ranking = np.argsort(mean_importance)[::-1]
    ranked_features = [(feature_names[i], importance_scores[i]) for i in ranking]
    
    return {
        "importance_scores": importance_dict,
        "ranked_features": ranked_features,
        "model_scores": all_scores,
        "importance_matrix": importance_matrix,
        "mean_importances": mean_importance
    }


# ----- Combined Analysis -----------------------------------------------------

def combined_feature_analysis(
    feat_table: Dict[str, Dict[str, float]],
    targets: Dict[str, Dict[str, Any]],
    feature_names: List[str],
    n_folds: int = 5,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Run both LASSO and Random Forest feature selection with cross-validation.
    Returns aggregated importance scores and rankings.
    """
    
    # Prepare data
    common_ids = sorted(set(feat_table.keys()) & set(targets.keys()))
    
    X = np.array([[feat_table[id_][feat] for feat in feature_names] for id_ in common_ids])
    y = np.array([targets[id_]["binary_targets"] for id_ in common_ids])
    
    # K-fold cross-validation
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    lasso_results = []
    rf_results = []
    
    print(f"\nRunning {n_folds}-fold cross-validation...")
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\nFold {fold_idx + 1}/{n_folds}")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # LASSO
        print("  Running LASSO...")
        lasso_res = lasso_feature_selection(
            X_train, y_train, X_val, y_val, feature_names
        )
        lasso_results.append(lasso_res)
        
        # Random Forest
        print("  Running Random Forest...")
        rf_res = random_forest_feature_selection(
            X_train, y_train, X_val, y_val, feature_names
        )
        rf_results.append(rf_res)
    
    # Aggregate results across folds
    # For LASSO
    lasso_scores_all = []
    for res in lasso_results:
        scores = [res["importance_scores"][feat] for feat in feature_names]
        lasso_scores_all.append(scores)
    
    lasso_mean_scores = np.mean(lasso_scores_all, axis=0)
    lasso_std_scores = np.std(lasso_scores_all, axis=0)
    
    # For Random Forest
    rf_scores_all = []
    for res in rf_results:
        scores = [res["importance_scores"][feat] for feat in feature_names]
        rf_scores_all.append(scores)
    
    rf_mean_scores = np.mean(rf_scores_all, axis=0)
    rf_std_scores = np.std(rf_scores_all, axis=0)
    
    # Combined ranking (average of normalized scores)
    combined_scores = (lasso_mean_scores + rf_mean_scores) / 2
    
    # Create final rankings
    lasso_ranking = sorted(
        [(feat, lasso_mean_scores[i], lasso_std_scores[i]) 
         for i, feat in enumerate(feature_names)],
        key=lambda x: x[1], reverse=True
    )
    
    rf_ranking = sorted(
        [(feat, rf_mean_scores[i], rf_std_scores[i]) 
         for i, feat in enumerate(feature_names)],
        key=lambda x: x[1], reverse=True
    )
    
    combined_ranking = sorted(
        [(feat, combined_scores[i]) for i, feat in enumerate(feature_names)],
        key=lambda x: x[1], reverse=True
    )
    
    # Count how often each feature was selected by LASSO (non-zero coefficient)
    lasso_selection_counts = {feat: 0 for feat in feature_names}
    for res in lasso_results:
        for feat in res["selected_features"]:
            lasso_selection_counts[feat] += 1
    
    return {
        "lasso_ranking": lasso_ranking,
        "rf_ranking": rf_ranking,
        "combined_ranking": combined_ranking,
        "lasso_selection_frequency": lasso_selection_counts,
        "n_folds": n_folds,
        "raw_results": {
            "lasso": lasso_results,
            "rf": rf_results
        }
    }


# ----- Visualization ---------------------------------------------------------

def create_visualizations(
    results: Dict[str, Any],
    output_dir: Path,
    top_k: int = 20
):
    """Create comprehensive visualizations of feature importance results."""
    
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 1. LASSO Feature Importance with Error Bars
    plt.figure(figsize=(12, 8))
    lasso_data = results["lasso_ranking"][:top_k]
    features = [x[0] for x in lasso_data]
    scores = [x[1] for x in lasso_data]
    errors = [x[2] for x in lasso_data]
    
    y_pos = np.arange(len(features))
    plt.barh(y_pos, scores, xerr=errors, alpha=0.7, color='skyblue', 
             error_kw={'linewidth': 1, 'capsize': 3})
    plt.yticks(y_pos, features)
    plt.xlabel('Importance Score (0-100)')
    plt.title(f'LASSO Feature Importance (Top {top_k})')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / 'lasso_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Random Forest Feature Importance with Error Bars
    plt.figure(figsize=(12, 8))
    rf_data = results["rf_ranking"][:top_k]
    features = [x[0] for x in rf_data]
    scores = [x[1] for x in rf_data]
    errors = [x[2] for x in rf_data]
    
    y_pos = np.arange(len(features))
    plt.barh(y_pos, scores, xerr=errors, alpha=0.7, color='lightgreen',
             error_kw={'linewidth': 1, 'capsize': 3})
    plt.yticks(y_pos, features)
    plt.xlabel('Importance Score (0-100)')
    plt.title(f'Random Forest Feature Importance (Top {top_k})')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / 'rf_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Combined Comparison Plot
    plt.figure(figsize=(14, 10))
    
    # Get top features from combined ranking
    combined_top = [x[0] for x in results["combined_ranking"][:top_k]]
    
    # Get scores for these features from both methods
    lasso_dict = {x[0]: x[1] for x in results["lasso_ranking"]}
    rf_dict = {x[0]: x[1] for x in results["rf_ranking"]}
    
    lasso_scores = [lasso_dict.get(feat, 0) for feat in combined_top]
    rf_scores = [rf_dict.get(feat, 0) for feat in combined_top]
    
    x = np.arange(len(combined_top))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 10))
    bars1 = ax.barh(x - width/2, lasso_scores, width, label='LASSO', alpha=0.8, color='skyblue')
    bars2 = ax.barh(x + width/2, rf_scores, width, label='Random Forest', alpha=0.8, color='lightgreen')
    
    ax.set_xlabel('Importance Score (0-100)')
    ax.set_title(f'Feature Importance Comparison (Top {top_k} Combined)')
    ax.set_yticks(x)
    ax.set_yticklabels(combined_top)
    ax.legend()
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'method_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. LASSO Selection Frequency
    selection_freq = results["lasso_selection_frequency"]
    selected_features = [(feat, count) for feat, count in selection_freq.items() if count > 0]
    selected_features.sort(key=lambda x: x[1], reverse=True)
    
    if selected_features:
        plt.figure(figsize=(12, 8))
        features = [x[0] for x in selected_features[:top_k]]
        counts = [x[1] for x in selected_features[:top_k]]
        
        plt.bar(range(len(features)), counts, alpha=0.7, color='coral')
        plt.xticks(range(len(features)), features, rotation=45, ha='right')
        plt.ylabel(f'Selection Frequency (out of {results["n_folds"]} folds)')
        plt.title('LASSO Feature Selection Frequency')
        plt.tight_layout()
        plt.savefig(output_dir / 'lasso_selection_frequency.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. Heatmap of top features correlation
    # This helps understand feature redundancy
    if len(combined_top) > 5:
        # Get feature values for correlation
        all_features = []
        for feat_dict in results["raw_results"]["lasso"][0]["coefficient_matrix"]:
            all_features.append(feat_dict)
        
        # Create correlation matrix visualization
        # (Note: This is a simplified version; in practice you'd compute from raw data)
        plt.figure(figsize=(10, 8))
        plt.title('Feature Importance Stability Across Methods')
        
        # Create a simple comparison matrix
        methods = ['LASSO', 'Random Forest']
        top_10_features = combined_top[:10]
        
        matrix = np.array([
            [lasso_dict.get(feat, 0) for feat in top_10_features],
            [rf_dict.get(feat, 0) for feat in top_10_features]
        ])
        
        sns.heatmap(matrix, 
                    xticklabels=top_10_features,
                    yticklabels=methods,
                    cmap='YlOrRd',
                    annot=True,
                    fmt='.1f',
                    cbar_kws={'label': 'Importance Score'})
        plt.xticks(rotation=45, ha='right')
        plt.title('Feature Importance Across Methods (Top 10)')
        plt.tight_layout()
        plt.savefig(output_dir / 'importance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()


# ----- Main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Feature selection using LASSO and Random Forest methods"
    )
    
    parser.add_argument("--collated_jsonl", required=True, 
                        help="Path to collated results JSONL")
    parser.add_argument("--features_jsonl", required=True,
                        help="Path to features JSONL")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for results")
    parser.add_argument("--n_folds", type=int, default=5,
                        help="Number of cross-validation folds")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--top_k", type=int, default=20,
                        help="Number of top features to visualize")
    
    args = parser.parse_args()
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    feat_table, feature_names = build_feature_table_single(args.features_jsonl)
    targets = build_targets_single(args.collated_jsonl)
    
    print(f"Found {len(feature_names)} features and {len(feat_table)} samples")
    
    # Run analysis
    results = combined_feature_analysis(
        feat_table, targets, feature_names,
        n_folds=args.n_folds, seed=args.seed
    )
    
    # Save numerical results
    print("\nSaving results...")
    
    # Save detailed rankings
    with open(output_dir / "feature_rankings.json", "w") as f:
        json.dump({
            "lasso_ranking": results["lasso_ranking"],
            "rf_ranking": results["rf_ranking"],
            "combined_ranking": results["combined_ranking"],
            "lasso_selection_frequency": results["lasso_selection_frequency"]
        }, f, indent=2)
    
    # Save summary for easy reading
    with open(output_dir / "summary.txt", "w") as f:
        f.write("FEATURE IMPORTANCE ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total features analyzed: {len(feature_names)}\n")
        f.write(f"Cross-validation folds: {args.n_folds}\n\n")
        
        f.write("TOP 15 FEATURES (Combined Ranking):\n")
        f.write("-" * 40 + "\n")
        for i, (feat, score) in enumerate(results["combined_ranking"][:15], 1):
            f.write(f"{i:2d}. {feat:<30} {score:>6.2f}\n")
        
        f.write("\n\nLASSO SELECTED FEATURES (>50% of folds):\n")
        f.write("-" * 40 + "\n")
        stable_features = [(feat, count) for feat, count in 
                          results["lasso_selection_frequency"].items() 
                          if count > args.n_folds / 2]
        stable_features.sort(key=lambda x: x[1], reverse=True)
        
        for feat, count in stable_features:
            f.write(f"{feat:<30} {count}/{args.n_folds} folds\n")
        
        f.write(f"\nTotal stable features: {len(stable_features)}\n")
    
    # Create visualizations
    print("Creating visualizations...")
    create_visualizations(results, output_dir, top_k=args.top_k)
    
    # Print summary to console
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\nTop 10 most important features (combined ranking):")
    for i, (feat, score) in enumerate(results["combined_ranking"][:10], 1):
        print(f"{i:2d}. {feat:<30} Score: {score:>6.2f}")
    
    print(f"\nNumber of features consistently selected by LASSO: "
          f"{len([f for f, c in results['lasso_selection_frequency'].items() if c > 0])}")
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()