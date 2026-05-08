import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def load_bruteforce(jsonl_path: str) -> pd.DataFrame:
    """Load the bruteforce all-resolutions jsonl."""
    rows = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "instruction" not in df.columns:
        raise ValueError("Expected 'instruction' column in bruteforce jsonl")
    if "image_id" not in df.columns:
        raise ValueError("Expected 'image_id' column in bruteforce jsonl")
    if "pred_result" not in df.columns:
        raise ValueError("Expected 'pred_result' column in bruteforce jsonl")
    if "resized_mpx_bucket" not in df.columns:
        raise ValueError("Expected 'resized_mpx_bucket' column in bruteforce jsonl")
    if "was_resized" not in df.columns:
        raise ValueError("Expected 'was_resized' column in bruteforce jsonl")

    # Example key: (image_id, instruction)
    df["example_id"] = df["image_id"].astype(str) + "|||" + df["instruction"].astype(str)
    return df


def load_selector(jsonl_path: str) -> pd.DataFrame:
    """Load the selector-head predictions jsonl."""
    rows = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "instruction" not in df.columns:
        raise ValueError("Expected 'instruction' column in selector jsonl")
    if "image_id" not in df.columns:
        raise ValueError("Expected 'image_id' column in selector jsonl")
    if "pred_bucket" not in df.columns:
        raise ValueError("Expected 'pred_bucket' column in selector jsonl")

    df["example_id"] = df["image_id"].astype(str) + "|||" + df["instruction"].astype(str)
    return df


def build_bucket_mapping(df_bf: pd.DataFrame):
    """
    Build a global mapping from resized_mpx_bucket -> index 0..K-1.
    Assumes same set of buckets across the dataset.
    """
    buckets = sorted(df_bf["resized_mpx_bucket"].dropna().unique())
    bucket_to_idx = {b: i for i, b in enumerate(buckets)}
    print("Buckets detected (sorted):", buckets)
    return buckets, bucket_to_idx


def build_example_level_stats(df_bf: pd.DataFrame):
    """
    From the bruteforce df, build:
      - example-level stats (baseline, oracle, pattern, #successes, etc.)
      - resolution-level pred_result dict for fast lookup later
    """
    buckets, bucket_to_idx = build_bucket_mapping(df_bf)
    K = len(buckets)

    # Dict: (example_id, resized_mpx_bucket) -> pred_result (bool)
    res_acc = {}
    for _, row in df_bf.iterrows():
        key = (row["example_id"], float(row["resized_mpx_bucket"]))
        # In case of duplicates, last one wins; usually there should be one per bucket.
        res_acc[key] = bool(row["pred_result"])

    example_rows = []

    for example_id, group in df_bf.groupby("example_id"):
        pattern_bits = np.zeros(K, dtype=int)

        # Fill pattern bits from pred_result per bucket
        for _, row in group.iterrows():
            bucket = float(row["resized_mpx_bucket"])
            if bucket not in bucket_to_idx:
                continue
            idx = bucket_to_idx[bucket]
            if bool(row["pred_result"]):
                pattern_bits[idx] = 1  # OR over any duplicates

        # Baseline row: prefer was_resized == False; fallback to smallest bucket
        baseline_mask = group["was_resized"] == False
        if baseline_mask.any():
            baseline_row = group[baseline_mask].iloc[0]
        else:
            # If no explicit baseline, fall back to the example's lowest bucket
            smallest_bucket = min(group["resized_mpx_bucket"])
            baseline_row = group[group["resized_mpx_bucket"] == smallest_bucket].iloc[0]

        baseline_success = bool(baseline_row["pred_result"])
        baseline_bucket = float(baseline_row["resized_mpx_bucket"])

        n_success = int(pattern_bits.sum())
        any_success = n_success > 0
        all_success = n_success == K
        pattern_str = "".join(str(int(b)) for b in pattern_bits)

        example_rows.append(
            {
                "example_id": example_id,
                "image_id": baseline_row["image_id"],
                "instruction": baseline_row["instruction"],
                "baseline_success": baseline_success,
                "baseline_bucket": baseline_bucket,
                "oracle_success": any_success,
                "n_success": n_success,
                "all_success": all_success,
                "pattern_str": pattern_str,
                # store bits for later correlation
                "pattern_bits": pattern_bits,
            }
        )

    df_ex = pd.DataFrame(example_rows)
    return df_ex, buckets, bucket_to_idx, res_acc


def analyze_oracle(df_ex: pd.DataFrame, buckets):
    """Part 1: Oracle gain structure and basic stats."""
    print("\n=== ORACLE VS BASELINE ACCURACY ===")
    baseline_acc = df_ex["baseline_success"].mean()
    oracle_acc = df_ex["oracle_success"].mean()
    print(f"Num examples: {len(df_ex)}")
    print(f"Baseline accuracy: {baseline_acc:.4f}")
    print(f"Oracle accuracy (any bucket correct): {oracle_acc:.4f}")
    print(f"Oracle - Baseline gap: {oracle_acc - baseline_acc:.4f}")

    print("\n=== DISTRIBUTION OF #SUCCESSES ACROSS BUCKETS ===")
    counts = df_ex["n_success"].value_counts().sort_index()
    for n, c in counts.items():
        print(f"#success = {n}: {c} examples ({c/len(df_ex):.3%})")

    # Pattern frequencies
    print("\n=== TOP 10 SUCCESS PATTERNS (pattern_str over buckets) ===")
    pattern_counts = df_ex["pattern_str"].value_counts().head(10)
    for pattern, c in pattern_counts.items():
        print(f"Pattern {pattern} : {c} examples ({c/len(df_ex):.3%})")

    # Per-bucket accuracy
    print("\n=== PER-BUCKET ACCURACY ===")
    # Reconstruct matrix of bits
    K = len(buckets)
    Y = np.stack(df_ex["pattern_bits"].to_list(), axis=0)  # shape (N, K)
    for k, bucket in enumerate(buckets):
        acc_k = Y[:, k].mean()
        print(f"Bucket {bucket}: accuracy = {acc_k:.4f}")

    # Random bucket baseline (uniform among all buckets)
    # E[#success] = mean(n_success / K)
    random_acc = (df_ex["n_success"] / float(K)).mean()
    print(f"\nRandom bucket (uniform over {K} buckets) expected accuracy: {random_acc:.4f}")

    # Best single bucket baseline (choose one bucket globally)
    best_bucket_acc = 0.0
    best_bucket = None
    for k, bucket in enumerate(buckets):
        acc_k = Y[:, k].mean()
        if acc_k > best_bucket_acc:
            best_bucket_acc = acc_k
            best_bucket = bucket
    print(f"Best fixed bucket: {best_bucket} with accuracy {best_bucket_acc:.4f}")

    # Pairwise correlations
    print("\n=== PAIRWISE CORRELATION BETWEEN BUCKET SUCCESSES ===")
    # Avoid division-by-zero warnings by checking constant columns
    # But most likely, each bucket has some variance.
    corr = np.corrcoef(Y, rowvar=False)
    corr_df = pd.DataFrame(corr, index=buckets, columns=buckets)
    print(corr_df.round(3).to_string())

    # Conditional accuracies P(b=1 | a=1)
    print("\n=== CONDITIONAL ACCURACIES P(bucket_b=1 | bucket_a=1) ===")
    cond_rows = []
    for i, ba in enumerate(buckets):
        mask_a1 = Y[:, i] == 1
        count_a1 = mask_a1.sum()
        if count_a1 == 0:
            continue
        for j, bb in enumerate(buckets):
            if i == j:
                continue
            cond = (Y[mask_a1, j] == 1).mean()
            cond_rows.append((ba, bb, cond, count_a1))

    cond_rows_sorted = sorted(cond_rows, key=lambda x: -x[2])
    for ba, bb, cond, count_a1 in cond_rows_sorted[:20]:
        print(
            f"P(bucket {bb} correct | bucket {ba} correct) = "
            f"{cond:.3f} (based on {count_a1} examples)"
        )


def analyze_selector(
    df_ex: pd.DataFrame,
    df_sel: pd.DataFrame,
    res_acc: dict,
    buckets,
    bucket_to_idx,
):
    """Part 2/3: effect of selector vs baseline."""
    print("\n=== SELECTOR ANALYSIS (KEEP/FIX/BREAK/KEEP-WRONG) ===")

    # Inner join on example_id: keep only examples that appear in both
    merged = pd.merge(df_sel, df_ex, on="example_id", how="inner", suffixes=("_sel", "_ex"))

    # Recompute selector success from bruteforce results, to stay consistent
    def lookup_selector_success(row):
        key = (row["example_id"], float(row["pred_bucket"]))
        return res_acc.get(key, None)

    merged["selector_success_bf"] = merged.apply(lookup_selector_success, axis=1)
    missing = merged["selector_success_bf"].isna().sum()
    if missing > 0:
        print(
            f"Warning: {missing} selector examples had no matching bruteforce "
            f"entry for (example_id, pred_bucket). They will be dropped."
        )
        merged = merged[merged["selector_success_bf"].notna()].copy()

    merged["selector_success_bf"] = merged["selector_success_bf"].astype(bool)

    # Aliases for readability
    b = merged["baseline_success"]
    s = merged["selector_success_bf"]

    keep_correct_mask = (b == True) & (s == True)
    fix_mask = (b == False) & (s == True)
    break_mask = (b == True) & (s == False)
    keep_wrong_mask = (b == False) & (s == False)

    total = len(merged)
    print(f"Total examples with selector & bruteforce: {total}")

    def bucket_stats(name, mask):
        subset = merged[mask]
        n = len(subset)
        print(f"\n-- {name} --")
        print(f"Count: {n} ({n/total:.3%})")
        if n == 0:
            return
        # pattern_str and n_success distributions
        print("Top patterns (pattern_str):")
        print(subset["pattern_str"].value_counts().head(10).to_string())
        print("\nDistribution of #successes across buckets:")
        print(subset["n_success"].value_counts().sort_index().to_string())

    bucket_stats("KEEP-CORRECT (baseline=1, selector=1)", keep_correct_mask)
    bucket_stats("FIX (baseline=0, selector=1)", fix_mask)
    bucket_stats("BREAK (baseline=1, selector=0)", break_mask)
    bucket_stats("KEEP-WRONG (baseline=0, selector=0)", keep_wrong_mask)

    # Global accuracies
    selector_acc = merged["selector_success_bf"].mean()
    baseline_acc = merged["baseline_success"].mean()
    oracle_acc = merged["oracle_success"].mean()
    print("\n=== ACCURACY SUMMARY (ON INTERSECTION SET) ===")
    print(f"Baseline accuracy: {baseline_acc:.4f}")
    print(f"Selector accuracy: {selector_acc:.4f}")
    print(f"Oracle accuracy:   {oracle_acc:.4f}")
    print(f"Selector - Baseline: {selector_acc - baseline_acc:.4f}")

    # For fun: see how much of oracle gap is recovered
    oracle_gap = oracle_acc - baseline_acc
    selector_gain = selector_acc - baseline_acc
    if oracle_gap > 0:
        print(f"Fraction of oracle gap recovered by selector: {selector_gain / oracle_gap:.3f}")
    else:
        print("Oracle gap is non-positive; nothing to recover.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bruteforce_jsonl", "-p", type=str, required=True,
                        help="Path to bruteforce all-resolutions jsonl file")
    parser.add_argument("--selector_jsonl", "-s", type=str, required=True,
                        help="Path to selector-head predictions jsonl file")
    args = parser.parse_args()

    df_bf = load_bruteforce(args.bruteforce_jsonl)
    df_sel = load_selector(args.selector_jsonl)

    print("Loaded bruteforce rows:", len(df_bf))
    print("Loaded selector rows:", len(df_sel))

    df_ex, buckets, bucket_to_idx, res_acc = build_example_level_stats(df_bf)

    analyze_oracle(df_ex, buckets)
    analyze_selector(df_ex, df_sel, res_acc, buckets, bucket_to_idx)


if __name__ == "__main__":
    main()
