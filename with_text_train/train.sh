#!/usr/bin/env bash
set -euo pipefail

PYTHON=python
SCRIPT=train_qwen25vl_tokens.py
CACHE_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/qwen"
OUT_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/qwen25_tokens_ovat_v2"

PAIRS_BALANCED="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced.txt"
PAIRS_NO_LEEWAY="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_no_leeway.txt"
PAIRS_SIMPLIFIED="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_simplified.txt"

# Baseline (defaults from your parser)
BASE_DMODEL="None"
BASE_DROPOUT=0.1
BASE_Q=64
BASE_H=8
BASE_L=1
BASE_LR=1e-4
BASE_WD=0.0
BASE_BS=4

run() {
  echo -e "\n==> $*"
  "$@"
}

baseline_run() {
  local ds_tag="$1"; local pairs="$2"
  local out_dir="${OUT_ROOT}/${ds_tag}/base"
  mkdir -p "$out_dir"
  run "$PYTHON" "$SCRIPT" \
    --pairs-file "$pairs" \
    --out-dir "$out_dir" --cache-fp16 \
    --save-name best.pt \
    --cache-dir "$CACHE_ROOT"
}

vary_one() {
  local ds_tag="$1"; local pairs="$2"; local tag="$3"; shift 3
  local out_dir="${OUT_ROOT}/${ds_tag}/${tag}"
  mkdir -p "$out_dir"
  run "$PYTHON" "$SCRIPT" \
    --pairs-file "$pairs" \
    --out-dir "$out_dir" --save-name best.pt \
    --cache-dir "$CACHE_ROOT" --cache-fp16 \
    --d-model "$BASE_DMODEL" --num-queries "$BASE_Q" --attn-layers "$BASE_L" --num-heads "$BASE_H" \
    --dropout "$BASE_DROPOUT" --lr "$BASE_LR" --weight-decay "$BASE_WD" \
    "$@"
}

sweep_dataset() {
  local ds_tag="$1"; local pairs="$2"
  echo "================================================================"
  echo "DATASET: ${ds_tag}  (pairs file: ${pairs})"
  echo "================================================================"

  # d-model
  vary_one "$ds_tag" "$pairs" "dmodel_256"   --d-model 256
  vary_one "$ds_tag" "$pairs" "dmodel_512"   --d-model 512

  # queries
  vary_one "$ds_tag" "$pairs" "q32"          --num-queries 32
  vary_one "$ds_tag" "$pairs" "q128"         --num-queries 128

  # layers
  vary_one "$ds_tag" "$pairs" "layers_2"     --attn-layers 2
  vary_one "$ds_tag" "$pairs" "layers_4"     --attn-layers 4

  # heads
  vary_one "$ds_tag" "$pairs" "heads_16"     --num-heads 16

  # dropout
  vary_one "$ds_tag" "$pairs" "dropout_0.05" --dropout 0.05
  vary_one "$ds_tag" "$pairs" "dropout_0.2"  --dropout 0.2

  # lr
  vary_one "$ds_tag" "$pairs" "lr_5e-5"      --lr 5e-5
  vary_one "$ds_tag" "$pairs" "lr_2e-4"      --lr 2e-4

  # weight decay
  vary_one "$ds_tag" "$pairs" "wd_0.01"      --weight-decay 0.01
}

# Run the strict baseline
baseline_run "pairs_no_leeway" "$PAIRS_NO_LEEWAY"
baseline_run "pairs_balanced" "$PAIRS_BALANCED"
baseline_run "pairs_simplified" "$PAIRS_SIMPLIFIED"

# Run OVAT sweeps for all three datasets
sweep_dataset "pairs_no_leeway" "$PAIRS_NO_LEEWAY"
sweep_dataset "pairs_balanced" "$PAIRS_BALANCED"
sweep_dataset "pairs_simplified" "$PAIRS_SIMPLIFIED"

echo -e "\nAll OVAT runs dispatched. Outputs are under: $OUT_ROOT"
