#!/bin/bash
#SBATCH --job-name=fresh-q2
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=fresh_q2_%A_%a.out
#SBATCH --no-requeue

set -euo pipefail
cd ~/SimuHome
unset VIRTUAL_ENV

export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1 OMP_NUM_THREADS=1

ROOT=${ROOT:-/data/user_data/$USER/simuhome}
export HF_HOME=$ROOT/hf

SFT=$ROOT/ckpt/sft4b_paper_merged
EPDIR=data/test_q2_fresh
QT=qt4-2

mkdir -p ~/logs results

ARMS=(SFT A B C D)
arm=${ARMS[$SLURM_ARRAY_TASK_ID]}
TAG=freshq2${arm}

test "$(find "$EPDIR" -name '*.json' | wc -l)" -eq 50

LORA_ARGS=()

if [ "$arm" = SFT ]; then
    MODEL=sft
else
    MODEL=b3$arm
    CK=$ROOT/ckpt/b3$arm
    test -s "$CK/adapter_model.safetensors"

    LORA_ARGS=(
        --enable-lora
        --max-lora-rank 32
        --lora-modules "$MODEL=$CK"
    )
fi

PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')

~/vllm-env/.venv/bin/vllm serve "$SFT" \
    --served-model-name sft \
    --host 127.0.0.1 \
    --port "$PORT" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    "${LORA_ARGS[@]}" \
    > ~/logs/vllm_$TAG.log 2>&1 &

VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT

for i in $(seq 1 150); do
    curl -fs "http://127.0.0.1:$PORT/v1/models" \
        >/dev/null && break
    kill -0 "$VPID" || exit 1
    sleep 5
done

curl -fs "http://127.0.0.1:$PORT/v1/models" >/dev/null

bash scripts/specs/run_eval_fresh_q2.sh \
    "$TAG" "$MODEL" "$PORT" "$QT"

.venv/bin/python scripts/babel/check_runs.py \
    eval "$TAG" "$MODEL" "$QT" "$EPDIR"

.venv/bin/python scripts/metrics.py \
    "$TAG" "$MODEL" "$QT" --epdir "$EPDIR"

cat results/metrics_$TAG.json
