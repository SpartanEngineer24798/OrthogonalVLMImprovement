#!/bin/bash
set -e  # stop on first error
set -o pipefail

MODEL_PATH="/share_1/users/eddie/models/Qwen2.5-VL-3B-UI-R1-E"
OUT_DIR="/share_1/users/eddie/RESIZE_SELECTOR/investigation"

# Common parameters
MAX_NEW_TOKENS=1024
QWEN_MIN_PIXELS=$((256*28*28))
QWEN_MAX_PIXELS=$((12000*28*28))
MPX_BUCKETS="1,2,4,6,8"
SEED=42

echo "=== Starting Qwen2.5-VL benchmark runs ==="
echo "Model: $MODEL_PATH"
echo "Outputs -> $OUT_DIR"
echo

python3 benchmark_script.py \
  --model_path "$MODEL_PATH" \
  --dataset_name screenspot \
  --test_json "/share_1/users/eddie/RESIZE_SELECTOR/data/ss_data/combined.json" \
  --image_path "/share_1/users/eddie/RESIZE_SELECTOR/data/ss_data/images" \
  --output_dir "$OUT_DIR" \
  --seed $SEED \
  --max_new_tokens $MAX_NEW_TOKENS \
  --mpx_buckets "$MPX_BUCKETS" \
  --qwen_min_pixels $QWEN_MIN_PIXELS \
  --qwen_max_pixels $QWEN_MAX_PIXELS

python3 benchmark_script.py \
  --model_path "$MODEL_PATH" \
  --dataset_name screenspot_pro \
  --test_json "/share_1/users/eddie/RESIZE_SELECTOR/data/ss_pro_data/annotations/combined.json" \
  --image_path "/share_1/users/eddie/RESIZE_SELECTOR/data/ss_pro_data/images" \
  --output_dir "$OUT_DIR" \
  --seed $SEED \
  --max_new_tokens $MAX_NEW_TOKENS \
  --mpx_buckets "$MPX_BUCKETS" \
  --qwen_min_pixels $QWEN_MIN_PIXELS \
  --qwen_max_pixels $QWEN_MAX_PIXELS

python3 benchmark_script.py \
  --model_path "$MODEL_PATH" \
  --dataset_name screenspot_v2 \
  --test_json "/share_1/users/eddie/RESIZE_SELECTOR/data/ssv2_data/samples.json" \
  --image_path "/share_1/users/eddie/RESIZE_SELECTOR/data/ssv2_data" \
  --output_dir "$OUT_DIR" \
  --seed $SEED \
  --max_new_tokens $MAX_NEW_TOKENS \
  --mpx_buckets "$MPX_BUCKETS" \
  --qwen_min_pixels $QWEN_MIN_PIXELS \
  --qwen_max_pixels $QWEN_MAX_PIXELS

echo
echo "All dataset runs completed"
echo "Results and visualizations are saved under: $OUT_DIR"