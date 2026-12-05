#!/bin/bash
#SBATCH --job-name=stage3-transfer
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=stage3_transfer_%A_%a.out
# Eval-only: benchmark the existing Stage 3 adapters (ckpt/b3{A,C,D}, trained by stage3.sbatch) on QT4-1 and QT4-3.
# No training. Array task i: arm = A/C/D (i % 3), split = qt4-1 (i < 3) or qt4-3 (i >= 3).
# Submit:  sbatch scripts/babel/stage3_transfer.sbatch
# Results: results/metrics_pb3{A,C,D}_q{1,3}.json, experiments/pb3{A,C,D}_q{1,3}_qt4-{1,3}_*
set -euo pipefail
cd ~/SimuHome
unset VIRTUAL_ENV
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH" UV_NO_SYNC=1 OMP_NUM_THREADS=1
ROOT=${ROOT:-/data/user_data/$USER/simuhome}
export HF_HOME=$ROOT/hf
SFT=$ROOT/ckpt/sft4b_paper_merged
mkdir -p ~/logs results

ARMS=(B C D); arm=${ARMS[$((SLURM_ARRAY_TASK_ID % 3))]}
N=$(( SLURM_ARRAY_TASK_ID < 3 ? 1 : 3 )); QT=qt4-$N
CK=$ROOT/ckpt/b3$arm; TAG=pb3${arm}_q$N
test -s "$CK/adapter_model.safetensors"
[ -f results/metrics_$TAG.json ] && { cat results/metrics_$TAG.json; exit 0; }

PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
~/vllm-env/.venv/bin/vllm serve "$SFT" --served-model-name sft --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.85 --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --enable-lora --max-lora-rank 32 --lora-modules "b3$arm=$CK" > ~/logs/vllm_$TAG.log 2>&1 &
VPID=$!; trap 'kill $VPID 2>/dev/null || true' EXIT
for i in $(seq 1 150); do curl -fs "http://127.0.0.1:$PORT/v1/models" >/dev/null && break; kill -0 $VPID || exit 1; sleep 5; done

rm -rf experiments/${TAG}_${QT}_* scripts/specs/${TAG}_${QT}_*.yaml
bash scripts/specs/run_eval_splits.sh $TAG b3$arm $PORT $QT
.venv/bin/python scripts/babel/check_runs.py eval "$TAG" "b3$arm" $QT data/benchmark
.venv/bin/python scripts/metrics.py $TAG b3$arm $QT
cat results/metrics_$TAG.json
