#!/usr/bin/env bash
set -euo pipefail

PYTHON=python
SCRIPT=train_qwen25vl_tokens.py

CACHE_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/qwen_cache"
OUT_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/qwen25_tokens_balanced_ablation"

PAIRS_100="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced.txt"
PAIRS_75="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_75.txt"
PAIRS_50="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_50.txt"
PAIRS_25="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_25.txt"

SEEDS=(2027 1984 1358)

# Match the previously working config
DMODEL=512
LAYERS=4
HEADS=8
Q=128
DROPOUT=0.1
LR=2e-4
WD=0.0

run() {
  echo -e "\n==> $*"
  "$@"
}

train_one() {
  local frac_tag="$1"
  local pairs_file="$2"
  local seed="$3"

  local out_dir="${OUT_ROOT}/${frac_tag}/seed_${seed}"
  mkdir -p "$out_dir"

  run "$PYTHON" "$SCRIPT" \
    --pairs-file "$pairs_file" \
    --seed "$seed" \
    --out-dir "$out_dir" \
    --save-name best.pt \
    --cache-dir "$CACHE_ROOT" \
    --cache-fp16 \
    --d-model "$DMODEL" \
    --num-queries "$Q" \
    --attn-layers "$LAYERS" \
    --num-heads "$HEADS" \
    --dropout "$DROPOUT" \
    --lr "$LR" \
    --weight-decay "$WD"
}

echo "=============================================================="
echo "Running balanced data ablation: 100%, 75%, 50%, 25%"
echo "Seeds: ${SEEDS[*]}"
echo "Hyperparams: d_model=${DMODEL}, layers=${LAYERS}, heads=${HEADS}, q=${Q}, lr=${LR}, dropout=${DROPOUT}, wd=${WD}"
echo "Outputs will be saved under: $OUT_ROOT"
echo "=============================================================="

for seed in "${SEEDS[@]}"; do
  train_one "balanced_100" "$PAIRS_100" "$seed"
  train_one "balanced_75"  "$PAIRS_75"  "$seed"
  train_one "balanced_50"  "$PAIRS_50"  "$seed"
  train_one "balanced_25"  "$PAIRS_25"  "$seed"
done

echo -e "\nAll ablation runs finished."