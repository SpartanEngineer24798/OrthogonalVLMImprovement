#!/usr/bin/env bash
set -Eeuo pipefail

# ========== Common ==========
PYTHON=python
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DEVICE="${DEVICE:-cuda}"

# Datasets (shared)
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
log()  { printf '[%s] %s\n' "$(ts)" "$*"; }
warn() { log "WARN: $*" >&2; }
err()  { log "ERROR: $*" >&2; }

# ========== PART A: QWEN25 tokens training ==========
SCRIPT_QWEN=train_qwen25vl_tokens.py
CACHE_ROOT_QWEN="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/ss"
OUT_ROOT_QWEN="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/sameset/qwen"
PAIRS="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/pairs_sameset.txt"

# Defaults for this trainer (kept here for clarity; your parser handles most)
BASE_DMODEL_QWEN="None"
BASE_DROPOUT_QWEN=0.1
BASE_Q_QWEN=64
BASE_H_QWEN=8
BASE_L_QWEN=1
BASE_LR_QWEN=1e-4
BASE_WD_QWEN=0.0
BASE_BS_QWEN=4

run_cmd() {
  log "→ $*"
  "$@"
}

baseline_run_qwen() {
  local out_dir="${OUT_ROOT_QWEN}/PAIRS/base"
  mkdir -p "$out_dir"
  run_cmd "$PYTHON" "$SCRIPT_QWEN" \
    --pairs-file "$PAIRS" \
    --out-dir "$out_dir" \
    --cache-fp16 \
    --save-name best.pt \
    --cache-dir "$CACHE_ROOT_QWEN" \
    --batch-size 1

}

# ========== PART B: "Original" training ==========
SCRIPT_ORIG="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/train_with_text.py"
CACHE_ROOT_ORIG="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/ss"
OUT_ROOT_ORIG="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/sameset/original"

BASE_DMODEL_ORIG=256
BASE_DROPOUT_ORIG=0.1
BASE_Q_ORIG=64
BASE_H_ORIG=8
BASE_LR_ORIG=1e-4
BASE_WD_ORIG=0.0
BASE_DEPTH_ORIG=1
ATTN_DROPOUT_ORIG=0
MOMENTUM_ORIG=0.9

skip_if_done_pt() {
  # "done" for training is presence of best.pt in the given out dir
  local out_dir="$1"
  local artifact="${out_dir}/best.pt"
  [[ -f "$artifact" ]]
}

baseline_run_orig() {
  local out_dir="${OUT_ROOT_ORIG}/PAIRS/base"
  mkdir -p "$out_dir"
  if skip_if_done_pt "$out_dir"; then
    log "Original baseline: skip (found ${out_dir}/best.pt)"
    return 0
  fi

  run_cmd "$PYTHON" "$SCRIPT_ORIG" \
    --pairs-file "$PAIRS" \
    --out-dir "$out_dir" \
    --cache-fp16 \
    --save-name best.pt \
    --cache-dir "$CACHE_ROOT_ORIG"\
    --batch-size 1
}

# ========== PART C: Lookups (run ONCE against the fresh training outputs) ==========

# QWEN lookup script + config
LOOKUP_QWEN="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/lookup_qwen_v2.py"
RESULTS_QWEN_BASE="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/sameset/qwen_results"
CACHE_QWEN_BASE="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/qwen_cache"
USE_CACHE_QWEN=1

run_lookup_qwen_once() {
  local train_root="$1"     # OUT_ROOT_QWEN
  local results_root="$2"   # RESULTS_QWEN_BASE

  log "Scanning for fresh QWEN checkpoints under: ${train_root}"
  while IFS= read -r -d '' pt; do
    # Mirror the relative structure (drop trailing /best.pt)
    local rel="${pt#${train_root%/}/}"      # e.g. PAIRS/base/best.pt
    local rel_dir="${rel%/best.pt}"         # e.g. PAIRS/base
    local model_base="${results_root%/}/${rel_dir}"
    mkdir -p "$model_base"

    # Optional shared cache directory per "root"
    local cache_dir=""
    if [[ "$USE_CACHE_QWEN" == "1" ]]; then
      cache_dir="${CACHE_QWEN_BASE}/${rel_dir%%/*}"  # e.g. cache/qwen_cache/PAIRS
      mkdir -p "$cache_dir"
    fi

    log "QWEN best.pt: $pt"
    log "Results dir: $model_base"

    for i in "${!NAMES[@]}"; do
      local name="${NAMES[$i]}"
      local jsonl="${JSONLS[$i]}"
      local imgroot="${IMAGEROOTS[$i]}"
      local out_dir="${model_base}/${name}"
      mkdir -p "$out_dir"

      # Idempotency: skip if summary exists
      if [[ -f "${out_dir}/summary.json" ]]; then
        log "[SKIP] ${name}: summary.json exists at ${out_dir}"
        continue
      fi

      set -x
      "$PYTHON" -u "$LOOKUP_QWEN" \
        --best_pt "$pt" \
        --precomputed_jsonl "$jsonl" \
        --image_root "$imgroot" \
        --device "$DEVICE" \
        --out_dir "$out_dir" \
        ${cache_dir:+--cache_dir "$cache_dir"} \
        --cache_fp16 \
        --cache_strict_mtime
      { set +x; } 2>/dev/null

      if [[ -f "${out_dir}/summary.json" ]]; then
        log "✓ Wrote: ${out_dir}/summary.json"
      else
        warn "Lookup completed but summary.json missing for ${out_dir}"
      fi
    done
  done < <(find "$train_root" -type f -name "best.pt" -print0 | sort -z)
}

# "Original" (classic) lookup script + config
LOOKUP_ORIG="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train/lookup_v2.py"
RESULTS_ORIG_BASE="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/sameset/original_results"
GLOBAL_CACHE_ORIG="/share_1/users/eddie/RESIZE_SELECTOR/with_text_train_output/cache/v2"

run_lookup_orig_once() {
  local train_root="$1"     # OUT_ROOT_ORIG
  local results_root="$2"   # RESULTS_ORIG_BASE
  mkdir -p "$results_root" "$GLOBAL_CACHE_ORIG"

  log "Scanning for fresh ORIGINAL checkpoints under: ${train_root}"
  while IFS= read -r -d '' pt; do
    local rel="${pt#${train_root%/}/}"   # e.g. PAIRS/base/best.pt
    local rel_dir="${rel%/best.pt}"
    local out_base="${results_root%/}/${rel_dir}"
    mkdir -p "$out_base"

    log "ORIG best.pt: $pt"
    log "Results dir: $out_base"

    for i in "${!NAMES[@]}"; do
      local name="${NAMES[$i]}"
      local jsonl="${JSONLS[$i]}"
      local imgroot="${IMAGEROOTS[$i]}"
      local run_dir="${out_base}/run_${name}"
      local summary="${run_dir}/summary_${name}.json"
      local results_jsonl="${run_dir}/results_${name}.jsonl"

      mkdir -p "$run_dir" "$GLOBAL_CACHE_ORIG"

      # Completed? Skip
      if [[ -f "$summary" ]]; then
        log "[SKIP] ${name}: found ${summary}"
        continue
      fi

      # Crash residue? Reset run dir
      if [[ -f "$results_jsonl" && ! -f "$summary" ]]; then
        warn "${name}: results exist but no summary → resetting ${run_dir}"
        rm -rf -- "$run_dir"
        mkdir -p "$run_dir"
      fi

      set -x
      "$PYTHON" -u "$LOOKUP_ORIG" \
        --images "$imgroot" \
        --precomp-jsonl "$jsonl" \
        --test-name "$name" \
        --output-dir "$out_base" \
        --best-pt "$pt" \
        --cache-dir "$GLOBAL_CACHE_ORIG"
      { set +x; } 2>/dev/null

      if [[ -f "$summary" ]]; then
        log "✓ Wrote: $summary"
      else
        warn "Lookup completed but summary missing for ${name} at ${run_dir}"
      fi
    done
  done < <(find "$train_root" -type f -name "best.pt" -print0 | sort -z)
}

# ========== MAIN ==========

# log "== TRAIN: QWEN25 tokens baseline =="
# baseline_run_qwen

# log "== TRAIN: ORIGINAL baseline =="
# baseline_run_orig

# log "== LOOKUP ONCE: QWEN outputs =="
# run_lookup_qwen_once "$OUT_ROOT_QWEN" "$RESULTS_QWEN_BASE"

log "== LOOKUP ONCE: ORIGINAL outputs =="
run_lookup_orig_once "$OUT_ROOT_ORIG" "$RESULTS_ORIG_BASE"

log "All done."
