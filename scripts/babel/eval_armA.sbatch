#!/bin/bash
#SBATCH --job-name=eval-armA
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=1,3
#SBATCH --output=eval_armA_%A_%a.out

set -euo pipefail
# qt4-2 is already benchmarked (Kaggle run, tag ps2A1 in results/episodes); only qt4-1 and qt4-3 remain
cd ~/SimuHome

unset VIRTUAL_ENV
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export HF_HOME=/data/user_data/$USER/simuhome/hf

SFT=/data/user_data/$USER/simuhome/ckpt/sft4b_paper_merged
ADAPTER=$PWD/ckpt/s2A1i1

QT=qt4-${SLURM_ARRAY_TASK_ID}
TAG=armA_babel_${SLURM_ARRAY_TASK_ID}

PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

~/vllm-env/.venv/bin/vllm serve "$SFT" \
    --served-model-name sft \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --enable-lora \
    --max-lora-rank 32 \
    --lora-modules "policy=$ADAPTER" \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    > ~/logs/vllm_${TAG}.log 2>&1 &

PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for i in $(seq 1 150); do
    curl -fs http://127.0.0.1:$PORT/v1/models \
        >/dev/null && break
    kill -0 "$PID" || exit 1
    sleep 5
done

curl -fs http://127.0.0.1:$PORT/v1/models

bash scripts/specs/run_eval_splits.sh "$TAG" policy "$PORT" "$QT"

.venv/bin/python scripts/babel/check_runs.py eval "$TAG" policy "$QT" data/benchmark
.venv/bin/python scripts/metrics.py "$TAG" policy "$QT"
