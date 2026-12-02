#!/bin/bash
#SBATCH --job-name=shared-roll
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=shared_roll_%j.out

set -euo pipefail
cd ~/SimuHome

unset VIRTUAL_ENV
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export HF_HOME=/data/user_data/$USER/simuhome/hf

SFT=/data/user_data/$USER/simuhome/ckpt/sft4b_paper_merged
TRAIN=data/generated/train2/episodes
DEV=data/generated/dev/episodes

test "$(find "$TRAIN" -name '*.json' | wc -l)" -eq 32
test "$(find "$DEV" -name '*.json' | wc -l)" -eq 80

[ -e data/dev ] || ln -s generated/dev/episodes data/dev

PORT=$(.venv/bin/python -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1]);s.close()')

~/vllm-env/.venv/bin/vllm serve "$SFT" \
    --served-model-name sft \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    > ~/logs/vllm_shared.log 2>&1 &

PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for i in $(seq 1 150); do
    curl -fs "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
    kill -0 "$PID" || exit 1
    sleep 5
done

curl -fs "http://127.0.0.1:$PORT/v1/models"

SEEDS=$(seq -s, 2501 2532)

for j in 1 3 5 7; do
    SEEDS=$SEEDS QT=qt4-1 PORT=$PORT \
        bash specs/run_policy.sh shared_j$j react feasible \
        0 0 "$TRAIN" sft 1.0 $((1000+j)) 50 1 &
    P1=$!

    k=$((j+1))
    SEEDS=$SEEDS QT=qt4-1 PORT=$PORT \
        bash specs/run_policy.sh shared_j$k react feasible \
        0 0 "$TRAIN" sft 1.0 $((1000+k)) 50 1 &
    P2=$!

    wait "$P1"
    wait "$P2"
done

echo "SHARED ROLLOUT GENERATION FINISHED"
