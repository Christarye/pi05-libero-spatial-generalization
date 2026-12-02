#!/usr/bin/env bash

set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
unset JAX_PLATFORMS
unset XLA_PYTHON_CLIENT_MEM_FRACTION

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$PROJECT_ROOT/../lerobot_datasets}"

mkdir -p logs

OUT="data/libero/evaluation/m20_heldout_v1"

M1="$PWD/checkpoints/pi05_oracle_standard_m20_lora/standard_500_m20/499"

M2="$PWD/checkpoints/pi05_oracle_cf_m20_lora/counterfactual_500_m20/499"

# Prevent duplicate evaluation managers.
exec 9>logs/m20_evaluation.lock

if ! flock -n 9; then
    echo "[ERROR] Another evaluation is running"
    exit 1
fi

for checkpoint in "$M1" "$M2"; do
    if [ ! -d "$checkpoint/params" ]; then
        echo "[ERROR] Missing checkpoint: $checkpoint"
        exit 1
    fi
done

PID=""

stop_policy() {

    if [ -n "$PID" ]; then

        echo "[STOP POLICY] PID=$PID"

        kill -TERM "$PID" 2>/dev/null || true

        wait "$PID" 2>/dev/null || true

        PID=""
    fi
}

cleanup() {

    code=$?

    stop_policy

    echo "Evaluation exit code: $code"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_policy() {

    for i in $(seq 1 300); do

        if ! kill -0 "$PID" 2>/dev/null; then
            echo "[ERROR] Policy exited unexpectedly"
            return 1
        fi

        if ss -H -lntp 'sport = :18080' \
            | grep -Fq "pid=$PID,"; then

            echo "[POLICY READY] PID=$PID"

            return 0
        fi

        sleep 2
    done

    echo "[ERROR] Policy startup timeout"
    return 1
}

run_model() {

    MODEL="$1"
    CONFIG="$2"
    CHECKPOINT="$3"

    if [ -n "$(ss -H -lnt 'sport = :18080')" ]; then

        echo "[ERROR] Port 18080 occupied"

        ss -lntp 'sport = :18080'

        return 1
    fi

    echo "===== START $MODEL ====="
    date

    if [ "$MODEL" = "M0_baseline" ]; then

        ./.venv/bin/python -u \
            scripts/serve_policy.py \
            --env LIBERO \
            --port 18080 \
            > "logs/heldout_policy_${MODEL}.log" 2>&1 &

    else

        ./.venv/bin/python -u \
            scripts/serve_policy.py \
            --port 18080 \
            policy:checkpoint \
            --policy.config="$CONFIG" \
            --policy.dir="$CHECKPOINT" \
            > "logs/heldout_policy_${MODEL}.log" 2>&1 &

    fi

    PID=$!

    echo "[START POLICY] $MODEL PID=$PID"

    wait_policy

    (
        source env_libero.sh

        "$PLUS_ROOT/.venv/bin/python" -u \
            examples/libero/evaluate_m20_heldout.py \
            --model "$MODEL" \
            --checkpoint-label "$CHECKPOINT" \
            --out "$OUT" \
            --tasks 7 9 \
            --episodes $(seq 20 49) \
            --video-episodes 20 30 40 \
            2>&1 | tee -a "logs/heldout_${MODEL}.log"
    )

    stop_policy

    echo "===== COMPLETE $MODEL ====="
    date

    sleep 3
}

run_model \
    M0_baseline \
    pi05_libero \
    official_pi05_libero

run_model \
    M1_standard \
    pi05_oracle_standard_m20_lora \
    "$M1"

run_model \
    M2_counterfactual \
    pi05_oracle_cf_m20_lora \
    "$M2"

echo "===== ALL EVALUATIONS COMPLETE ====="
date
