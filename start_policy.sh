#!/usr/bin/env bash

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD

mkdir -p logs

# Check whether port 18080 is occupied.
if ss -H -lnt 'sport = :18080' | grep -q .; then
    echo "[WARNING] Port 18080 is already occupied."
    ss -lntp 'sport = :18080'
    exit 1
fi

# Check whether an existing policy is still loading.
if pgrep -u "$USER" -af \
    'python.*scripts/serve_policy.py'; then
    echo "[WARNING] An existing policy process was found."
    echo "Check whether the model is still loading."
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

LOG="logs/policy_$(date +%Y%m%d_%H%M%S).log"

nohup ./.venv/bin/python -u \
    scripts/serve_policy.py \
    --env LIBERO \
    --port 18080 \
    > "$LOG" 2>&1 < /dev/null &

PID=$!

echo "$PID" > logs/policy.pid

echo "[STARTED] PID: $PID"
echo "[LOG] $LOG"
