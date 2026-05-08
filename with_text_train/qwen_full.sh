#!/usr/bin/env bash
set -euo pipefail

SELECTOR_CKPT="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/qwen25_tokens_ovat_v2/pairs_balanced/base/best.pt"
OUT_DIR="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/qwen25_tokens_ovat_v2_results_fullpipeline"

BASELINE_SS="/share_1/users/eddie/RESIZE_SELECTOR/multiscale/prediction_results/prediction_results_ss-ui-r1-multires.jsonl"
BASELINE_SSV2="/share_1/users/eddie/RESIZE_SELECTOR/multiscale/prediction_results/prediction_results_ssv2-ui-r1-multires.jsonl"
BASELINE_SSPRO="/share_1/users/eddie/RESIZE_SELECTOR/multiscale/prediction_results/prediction_results_ui-r1-multires.jsonl"

SELECTOR_MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"   # front-end used in training (VLModel)
BACKBONE_MODEL_ID="/share_1/users/eddie/models/Qwen2.5-VL-3B-UI-R1-E"

MODEL_DTYPE="auto"

MAX_NEW_TOKENS=1024

IMAGE_ROOT_SS="/share_1/users/eddie/RESIZE_SELECTOR/data/ss_data"
TEST_JSON_SS="/share_1/users/eddie/RESIZE_SELECTOR/data/ss_data/combined.json"

IMAGE_ROOT_SSV2="/share_1/users/eddie/RESIZE_SELECTOR/data/ssv2_data"
TEST_JSON_SSV2="/share_1/users/eddie/RESIZE_SELECTOR/data/ssv2_data/samples.json"

IMAGE_ROOT_SSPRO="/share_1/users/eddie/RESIZE_SELECTOR/data/ss_pro_data"
TEST_JSON_SSPRO="/share_1/users/eddie/RESIZE_SELECTOR/data/ss_pro_data/annotations/combined.json"

BENCHMARK_SIZE=""

run_one () {
  local DATASET_NAME="$1"
  local IMAGE_ROOT="$2"
  local TEST_JSON="$3"
  local BASELINE_FILE="$4"
  local TEST_NAME="$5"

  echo "========================================================================"
  echo " Running dataset: ${DATASET_NAME}"
  echo "  - image_root:   ${IMAGE_ROOT}"
  echo "  - test_json:    ${TEST_JSON}"
  echo "  - baseline:     ${BASELINE_FILE}"
  echo "  - save to:      ${OUT_DIR}"
  echo "  - selector ckpt:${SELECTOR_CKPT}"
  echo "  - selector id:  ${SELECTOR_MODEL_ID}"
  echo "  - backbone id:  ${BACKBONE_MODEL_ID}"
  echo "========================================================================"

  python3 /share_1/users/eddie/RESIZE_SELECTOR/with_text_train/qwen_full_pipeline.py \
    --selector_checkpoint "${SELECTOR_CKPT}" \
    --selector_model_id "${SELECTOR_MODEL_ID}" \
    --backbone_model_id "${BACKBONE_MODEL_ID}" \
    --model_dtype "${MODEL_DTYPE}" \
    --dataset_name "${DATASET_NAME}" \
    --image_path "${IMAGE_ROOT}" \
    --test_json "${TEST_JSON}" \
    --output_dir "${OUT_DIR}" \
    --test_name "${TEST_NAME}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --baseline_results_jsonl "${BASELINE_FILE}" \
    ${BENCHMARK_SIZE:+--benchmark_size "${BENCHMARK_SIZE}"}
}

mkdir -p "${OUT_DIR}"

# 1) ScreenSpot
run_one "screenspot"     "${IMAGE_ROOT_SS}"   "${TEST_JSON_SS}"   "${BASELINE_SS}"   "ss"

# 2) ScreenSpot V2
run_one "screenspot_v2"  "${IMAGE_ROOT_SSV2}" "${TEST_JSON_SSV2}" "${BASELINE_SSV2}" "ssv2"

# 3) ScreenSpot Pro
run_one "screenspot_pro" "${IMAGE_ROOT_SSPRO}" "${TEST_JSON_SSPRO}" "${BASELINE_SSPRO}" "sspro"

echo "All runs completed. Results and summaries are under:"
echo "  ${OUT_DIR}"
