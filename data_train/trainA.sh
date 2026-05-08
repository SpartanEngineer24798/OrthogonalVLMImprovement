#!/usr/bin/env bash

mkdir -p logs
mkdir -p /share_1/users/eddie/data_train_output/sweep_bs64/phaseA

# LR = 3e-5
log="logs/phaseA_lr_3e-5.log"
{
  echo "Run started: $(date)"
  python train.py \
    --pairs-file pairs.txt \
    --lr 3e-5 --weight-decay 1e-4 \
    --epochs 40 --early-stop-patience 3 \
    --k-folds 3 --batch-size 64 \
    --cache-dir /share_1/users/eddie/data_train_output/features_cache \
    --out-dir /share_1/users/eddie/data_train_output/sweep_bs64/phaseA/lr_3e-5 \
    --wandb --wandb-project Resize_Head --wandb-run-name phaseA_lr_3e-5
  echo "Training Run ended: $(date)"

  
} 2>&1 | tee -a "$log"
