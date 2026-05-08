#!/usr/bin/env bash
set -euo pipefail

PYTHON=python
SCRIPT=/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/train_with_text.py
CACHE_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/v2/"
OUT_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/dino_distilbert_v2"

PAIRS_BALANCED="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced.txt"
PAIRS_NO_LEEWAY="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_no_leeway.txt"
PAIRS_SIMPLIFIED="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_simplified.txt"

# Baseline (defaults from your parser)
BASE_DMODEL=256
BASE_DROPOUT=0.1
BASE_Q=64
BASE_H=8
BASE_LR=1e-4
BASE_WD=0.0
BASE_DEPTH=1
ATTN_DROPOUT=0
MOMENTUM=0.9

log_fail() {
  echo "!! FAILED: $*"
}

run() {
  echo -e "\n==> $*"
  # With `set -e`, wrap in `if ! ...` so a non-zero exit doesn't kill the script.
  if ! "$@"; then
    log_fail "$*"
    return 0
  fi
}

skip_if_done() {
  local out_dir="$1"
  local artifact="${out_dir}/best.pt"
  if [[ -f "$artifact" ]]; then
    echo "-- Skipping (found ${artifact})"
    return 0
  fi
  return 1
}

baseline_run() {
  local ds_tag="$1"; local pairs="$2"
  local out_dir="${OUT_ROOT}/${ds_tag}/base"
  mkdir -p "$out_dir"

  if skip_if_done "$out_dir"; then return 0; fi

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

  if skip_if_done "$out_dir"; then return 0; fi

  run "$PYTHON" "$SCRIPT" \
    --pairs-file "$pairs" \
    --out-dir "$out_dir" --save-name best.pt \
    --cache-dir "$CACHE_ROOT" --cache-fp16 \
    --d-model "$BASE_DMODEL" --num-queries "$BASE_Q" --num-heads "$BASE_H" \
    --dropout "$BASE_DROPOUT" --lr "$BASE_LR" --weight-decay "$BASE_WD" \
    --depth "$BASE_DEPTH" --attn-dropout "$ATTN_DROPOUT" --momentum "$MOMENTUM" \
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

  # Depth
  vary_one "$ds_tag" "$pairs" "depth_2"      --depth 2
  vary_one "$ds_tag" "$pairs" "depth_4"      --depth 4

  # heads
  vary_one "$ds_tag" "$pairs" "heads_16"     --num-heads 16

  # dropout
  vary_one "$ds_tag" "$pairs" "dropout_0.05" --dropout 0.05
  vary_one "$ds_tag" "$pairs" "dropout_0.2"  --dropout 0.2
  vary_one "$ds_tag" "$pairs" "attn_dropout_0.2"  --attn-dropout 0.2
  vary_one "$ds_tag" "$pairs" "attn_dropout_0.05" --attn-dropout 0.05

  # lr
  vary_one "$ds_tag" "$pairs" "lr_5e-5"      --lr 5e-5
  vary_one "$ds_tag" "$pairs" "lr_2e-4"      --lr 2e-4

  # weight decay
  vary_one "$ds_tag" "$pairs" "wd_0.01"      --weight-decay 0.01

  # momentum  (fixed: this used to pass --weight-decay by accident)
  vary_one "$ds_tag" "$pairs" "momentum_0.7" --momentum 0.7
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
