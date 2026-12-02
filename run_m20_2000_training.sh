#!/usr/bin/env bash

set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
unset JAX_PLATFORMS
unset XLA_PYTHON_CLIENT_MEM_FRACTION

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$PROJECT_ROOT/../lerobot_datasets}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false

mkdir -p logs

trap 'echo "Training script exit code: $?"' EXIT

if [ -n "$(ss -H -lnt 'sport = :18080')" ]; then
    echo "[ERROR] Policy server is still running"
    exit 1
fi

echo "===== TRAINING START ====="
date

echo "===== M1 STANDARD LORA ====="

./.venv/bin/python -u scripts/train.py \
    pi05_oracle_standard_m20_2000_lora \
    --exp-name standard_2000_m20 \
    2>&1 | tee logs/train_standard_2000_m20.log

echo "===== M1 COMPLETE ====="
date

echo "===== M2 COUNTERFACTUAL LORA ====="

./.venv/bin/python -u scripts/train.py \
    pi05_oracle_cf_m20_2000_lora \
    --exp-name counterfactual_2000_m20 \
    2>&1 | tee logs/train_counterfactual_2000_m20.log

echo "===== M2 COMPLETE ====="
date

echo "===== ALL TRAINING COMPLETE ====="
