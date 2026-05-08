#!/usr/bin/env bash
# final_train_and_infer.sh — trains the best Qwen config, then runs inference
set -euo pipefail

# ---------------------------
#  CONFIG: TRAINING
# ---------------------------
PYTHON=python
TRAIN_SCRIPT=train_qwen25vl_tokens.py

CACHE_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/qwen_cache"
OUT_ROOT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/qwen25_tokens_ovat_v2"
PAIRS_SIMPLIFIED="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_balanced_simplified.txt"

# Final best hyperparameters
DMODEL=512
LAYERS=4
HEADS=8
Q=128
DROPOUT=0.1
LR=2e-4
WD=0.0

OUT_DIR="${OUT_ROOT}/final_pairs_simplified_l${LAYERS}_d${DMODEL}_q${Q}_lr${LR}_do${DROPOUT}_wd${WD}"
mkdir -p "${OUT_DIR}"

echo "================================================================"
echo " TRAINING FINAL QWEN MODEL"
echo "================================================================"
echo "Output Dir: ${OUT_DIR}"
echo "Pairs File: ${PAIRS_SIMPLIFIED}"

${PYTHON} "${TRAIN_SCRIPT}" \
  --pairs-file "${PAIRS_SIMPLIFIED}" \
  --out-dir "${OUT_DIR}" \
  --save-name best.pt \
  --cache-dir "${CACHE_ROOT}" \
  --cache-fp16 \
  --d-model "${DMODEL}" \
  --num-queries "${Q}" \
  --attn-layers "${LAYERS}" \
  --num-heads "${HEADS}" \
  --dropout "${DROPOUT}" \
  --lr "${LR}" \
  --weight-decay "${WD}"

echo "================================================================"
echo " TRAINING DONE — BEGIN INFERENCE"
echo "================================================================"

# ---------------------------
#  CONFIG: INFERENCE
# ---------------------------
RESULTS_BASE="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/qwen25_tokens_ovat_v2_results"
LOOKUP_QWEN="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/lookup_qwen_v2.py"
CACHE_BASE="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/qwen_cache"
USE_CACHE=1
DEVICE="${DEVICE:-cuda}"

declare -a NAMES=("screenspot" "screenspotv2" "screenspot-pro")
declare -a JSONLS=(
  "/share_1/users/eddie/RESIZE_SELECTOR/multiscale/prediction_results/prediction_results_ss-ui-r1-multires.jsonl"
  "/share_1/users/eddie/RESIZE_SELECTOR/multiscale/prediction_results/prediction_results_ssv2-ui-r1-multires.jsonl"
  "/share_1/users/eddie/RESIZE_SELECTOR/multiscale/prediction_results/prediction_results_ui-r1-multires.jsonl"
)
declare -a IMAGEROOTS=(
  "/share_1/users/eddie/RESIZE_SELECTOR/data/ss_data/images"
  "/share_1/users/eddie/RESIZE_SELECTOR/data/ssv2_data/data"
  "/share_1/users/eddie/RESIZE_SELECTOR/data/ss_pro_data/images"
)

ts() { date +"%Y-%m-%d %H:%M:%S"; }

BEST_PT="${OUT_DIR}/best.pt"
ROOT_NAME="final_pairs_simplified"
OUT_BASE="${RESULTS_BASE}/${ROOT_NAME}"

mkdir -p "${OUT_BASE}"
CACHE_DIR=""
if [[ "${USE_CACHE}" == "1" ]]; then
  CACHE_DIR="${CACHE_BASE}/${ROOT_NAME}"
  mkdir -p "${CACHE_DIR}"
fi

echo "[$(ts)] Using checkpoint: ${BEST_PT}"
echo "[$(ts)] Results base:     ${OUT_BASE}"

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  jsonl="${JSONLS[$i]}"
  imgroot="${IMAGEROOTS[$i]}"
  out_dir="${OUT_BASE}/${name}"
  mkdir -p "${out_dir}"

  echo "[$(ts)] -> Running inference: ${name}"
  set -x
  ${PYTHON} -u "${LOOKUP_QWEN}" \
    --best_pt "${BEST_PT}" \
    --precomputed_jsonl "${jsonl}" \
    --image_root "${imgroot}" \
    --device "${DEVICE}" \
    --out_dir "${out_dir}" \
    ${CACHE_DIR:+--cache_dir "${CACHE_DIR}"} \
    --cache_fp16 \
    --cache_strict_mtime
  { set +x; } 2>/dev/null

  echo "[$(ts)] Finished: ${out_dir}/summary.json"
done

echo "[$(ts)] All done — final training and inference completed."
