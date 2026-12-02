#!/bin/bash
#SBATCH --job-name=stage3
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=stage3_%x_%A_%a.out
# Stage 3 (same design as scripts/kaggle/stage3_arm.ipynb, on one Babel GPU per job, bf16; every step resumes after preemption).
# One difference: MAX_SEQ=192 trains on the whole pool (24 groups x 8); the Kaggle notebook keeps arm A's MAX_SEQ=120, which
# randomly drops 72 of the 192 trajectories (the same ones in every arm). Never mix arms across the two machines.
#   pool : 8 SFT rollouts (T=1.0) on each of the first N2 QT4-2 training episodes (data/train_q2)
#   arm  : array task 0/1/2 = D (v2g) / A (bin) / C (v2): score the shared pool, one GRPO update from SFT
#          (arm A's movement recipe, LoRA SEED=0), then benchmark the adapter on the 50 QT4-2 episodes
# Submit:
#   J=$(sbatch --parsable scripts/babel/stage3.sbatch pool)
#   sbatch --dependency=afterok:$J --array=0-2 scripts/babel/stage3.sbatch arm
# Results: results/metrics_pb3{D,A,C}.json, experiments/pb3*_qt4-2_*, results/b3*_train_log.jsonl
set -euo pipefail
cd ~/SimuHome
unset VIRTUAL_ENV
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH" UV_NO_SYNC=1 OMP_NUM_THREADS=1
ROOT=${ROOT:-/data/user_data/$USER/simuhome}
export HF_HOME=$ROOT/hf
SFT=$ROOT/ckpt/sft4b_paper_merged
P=b3pool; N2=${N2:-24}
mkdir -p ~/logs traces results
grep -qs FIREWORKS_API_KEY .env || echo "FIREWORKS_API_KEY=unused" >> .env   # run_policy.sh sources .env; feasible runs never call the judge

serve() {  # serve <log_tag> [lora_name=path]: SFT on a free port, killed when the job exits
  PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
  ~/vllm-env/.venv/bin/vllm serve "$SFT" --served-model-name sft --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.85 --enable-prefix-caching \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    ${2:+--enable-lora --max-lora-rank 32 --lora-modules "$2"} > ~/logs/vllm_$1.log 2>&1 &
  VPID=$!; trap 'kill $VPID 2>/dev/null || true' EXIT
  for i in $(seq 1 150); do curl -fs "http://127.0.0.1:$PORT/v1/models" >/dev/null && return; kill -0 $VPID || break; sleep 5; done
  tail -n 30 ~/logs/vllm_$1.log; exit 1
}

if [ "${1:-}" = pool ]; then
  [ -f ~/logs/$P.rolldone ] && { echo "pool already done"; exit 0; }
  rm -rf experiments/${P}* traces/${P}* scripts/specs/${P}*.yaml   # restart cleanly after preemption
  serve $P
  seeds=$(ls data/train_q2 | sed -E 's/.*seed_([0-9]+).json/\1/' | sort -n | head -$N2 | paste -sd, -)
  pids=()
  for j in 1 2 3 4 5 6 7 8; do
    SEEDS=$seeds QT=qt4-2 PORT=$PORT scripts/specs/run_policy.sh ${P}q2_j$j react feasible 0 0 data/train_q2 sft 1.0 $((300100 + j)) 50 1 &
    pids+=($!); sleep 3
  done
  wait "${pids[@]}" || true   # not a bare wait: that would also wait on the vLLM server
  echo "pool: $(ls experiments/${P}q2_j*/sft/*seed_*.json | wc -l) episodes, $(grep -l '"error_category": "infra"' experiments/${P}q2_j*/sft/*.json | wc -l) infra-failed"
  touch ~/logs/$P.rolldone
  exit 0
fi

ARMS=(D A C); REWS=(v2g bin v2)
arm=${ARMS[$SLURM_ARRAY_TASK_ID]}; rew=${REWS[$SLURM_ARRAY_TASK_ID]}; CK=$ROOT/ckpt/b3$arm; TAG=pb3$arm
test -f ~/logs/$P.rolldone
[ -s data/b3$arm.jsonl ] || env REWARD=$rew ADV=grpo KAPPA=0 SELECT=random POS_BOOST=0 MAX_RECORDS=192 QT=qt4-2 \
  .venv/bin/python scripts/build_rl_recipe.py data/b3$arm.jsonl ${P}q2_j sft data/train_q2
echo "b3$arm: $(wc -l < data/b3$arm.jsonl) records (REWARD=$rew)"
if [ ! -f $CK/adapter_config.json ]; then
  export WANDB_MODE=${WANDB_MODE:-offline} WANDB_PROJECT=${WANDB_PROJECT:-simuhome-rl} WANDB_DIR=$ROOT WANDB_NAME=stage3-$arm REWARD=$rew
  T="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=2 ACC=2 MAX_SEQ=192 LOSS_NORM=tokens KL_STOP=0.1 SEED=0 LOG=results/b3${arm}_train_log.jsonl"
  rm -f results/b3${arm}_train_log.jsonl
  env $T .train-venv/bin/python scripts/grpo_train2.py data/b3$arm.jsonl $CK $SFT - 2>&1 | tee ~/logs/b3${arm}_train.log || true
  if [ ! -f $CK/adapter_config.json ] && grep -q OutOfMemory ~/logs/b3${arm}_train.log; then
    rm -f results/b3${arm}_train_log.jsonl
    env $T MAXLEN=8000 .train-venv/bin/python scripts/grpo_train2.py data/b3$arm.jsonl $CK $SFT - 2>&1 | tee ~/logs/b3${arm}_train.log
  fi
  test -f $CK/adapter_config.json
fi
if [ ! -f results/metrics_$TAG.json ]; then
  rm -rf experiments/${TAG}_qt4-2_* scripts/specs/${TAG}_qt4-2_*.yaml
  serve $TAG "b3$arm=$CK"
  scripts/specs/run_eval_splits.sh $TAG b3$arm $PORT qt4-2
  .venv/bin/python scripts/metrics.py $TAG b3$arm qt4-2
fi
cat results/metrics_$TAG.json
