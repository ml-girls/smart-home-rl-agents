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
P=b3pool; N2=24
export WANDB_ENTITY=${WANDB_ENTITY:-idlproject}
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=$HOME/SimuHome
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p ~/logs traces results
test -s .env || { echo "Missing .env; configure API credentials first" >&2; exit 1; }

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
  if [ -f ~/logs/$P.rolldone ]; then
    .venv/bin/python scripts/babel/check_runs.py pool "$P" sft qt4-2 data/train_q2
    exit 0
  fi
  seeds=$(find data/train_q2 -maxdepth 1 -name 'qt4-2_feasible_seed_*.json' | sed -E 's/.*seed_([0-9]+).json/\1/' | sort -n | paste -sd, -)
  test "$(find data/train_q2 -maxdepth 1 -name 'qt4-2_feasible_seed_*.json' | wc -l)" -eq "$N2"
  serve $P
  for j in 1 3 5 7; do
    pids=()
    for k in "$j" "$((j+1))"; do
      run=${P}q2_j$k
      if .venv/bin/python scripts/babel/check_runs.py shard "$run" sft qt4-2 data/train_q2; then continue; fi
      # Move only incomplete shards aside; preserve their logs/results for debugging.
      for path in "experiments/$run" "traces/$run.jsonl" "scripts/specs/$run.yaml"; do
        [ ! -e "$path" ] || mv "$path" "$path.failed.${SLURM_JOB_ID:-$$}.$(date +%s)"
      done
      SEEDS=$seeds QT=qt4-2 PORT=$PORT scripts/specs/run_policy.sh "$run" react feasible 0 0 data/train_q2 sft 1.0 $((300100 + k)) 50 1 &
      pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [ "$failed" -eq 0 ] || exit 1
  done
  .venv/bin/python scripts/babel/check_runs.py pool "$P" sft qt4-2 data/train_q2
  touch ~/logs/$P.rolldone
  exit 0
fi

ARMS=(D A C B); REWS=(v2g bin v2 eq1)  # task 3 is optional Eq.1 comparator
arm=${ARMS[$SLURM_ARRAY_TASK_ID]}; rew=${REWS[$SLURM_ARRAY_TASK_ID]}; CK=$ROOT/ckpt/b3$arm; TAG=pb3$arm
test -f ~/logs/$P.rolldone
.venv/bin/python scripts/babel/check_runs.py pool "$P" sft qt4-2 data/train_q2
env REWARD=$rew ADV=grpo KAPPA=0 SELECT=random POS_BOOST=0 MAX_RECORDS=192 QT=qt4-2 \
  .venv/bin/python scripts/build_rl_recipe.py data/b3$arm.jsonl ${P}q2_j sft data/train_q2
echo "b3$arm: $(wc -l < data/b3$arm.jsonl) records (REWARD=$rew)"
test "$(wc -l < data/b3$arm.jsonl)" -eq 192
if [ ! -s "$CK/adapter_model.safetensors" ] || [ ! -f "$CK/adapter_config.json" ]; then
  export WANDB_MODE=${WANDB_MODE:-offline} WANDB_PROJECT=${WANDB_PROJECT:-simuhome-rl} WANDB_DIR=$HOME/SimuHome WANDB_NAME=stage3-$arm REWARD=$rew
  T="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=2 ACC=2 MAX_SEQ=192 MAXLEN=14000 LOSS_NORM=tokens KL_STOP=0.1 SEED=0 LOG=results/b3${arm}_train_log.jsonl"
  rm -f results/b3${arm}_train_log.jsonl
  env $T .train-venv/bin/python scripts/grpo_train2.py data/b3$arm.jsonl $CK $SFT - 2>&1 | tee ~/logs/b3${arm}_train.log
  test -s "$CK/adapter_model.safetensors"
  test -f "$CK/adapter_config.json"
fi
if [ ! -f results/metrics_$TAG.json ]; then
  rm -rf experiments/${TAG}_qt4-2_* scripts/specs/${TAG}_qt4-2_*.yaml
  serve $TAG "b3$arm=$CK"
  scripts/specs/run_eval_splits.sh $TAG b3$arm $PORT qt4-2
  .venv/bin/python scripts/babel/check_runs.py eval "$TAG" "b3$arm" qt4-2 data/benchmark
  .venv/bin/python scripts/metrics.py $TAG b3$arm qt4-2
fi
cat results/metrics_$TAG.json
