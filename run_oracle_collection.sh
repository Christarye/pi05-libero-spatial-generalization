#!/usr/bin/env bash

set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

source env_libero.sh

mkdir -p logs

echo "===== COLLECTION START ====="
date

echo "===== CHECK POLICY SERVER ====="

if [ -z "$(ss -H -lnt 'sport = :18080')" ]; then
    echo "[ERROR] Policy server is not running"
    exit 1
fi

echo "===== STANDARD COLLECTION ====="

"$PLUS_ROOT/.venv/bin/python" -u \
    examples/libero/collect_oracle_data_v2.py \
    --group standard \
    --tasks 7 9 \
    --episodes $(seq 0 9) \
    --attempts 2 \
    --max-steps 260 \
    --tag oracle_v2_train_standard \
    2>&1 | tee -a logs/oracle_v2_train_standard.log

echo "===== SWAP COLLECTION ====="

"$PLUS_ROOT/.venv/bin/python" -u \
    examples/libero/collect_oracle_data_v2.py \
    --group swap \
    --tasks 7 9 \
    --episodes $(seq 0 9) \
    --attempts 2 \
    --max-steps 260 \
    --tag oracle_v2_train_swap \
    2>&1 | tee -a logs/oracle_v2_train_swap.log

echo "===== STANDARD SUMMARY ====="

python3 examples/libero/analyze_oracle_data.py \
    --tag oracle_v2_train_standard

echo "===== SWAP SUMMARY ====="

python3 examples/libero/analyze_oracle_data.py \
    --tag oracle_v2_train_swap

echo "===== COLLECTION COMPLETE ====="
date
