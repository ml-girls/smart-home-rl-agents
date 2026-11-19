#!/bin/bash
# usage: grpo_loop.sh <tag> <start_model_path> <iters> <first_seed> [lr] [samples]
# Each iteration: serve policy -> G rollouts/episode -> group-normalised advantages -> LoRA update -> merge.
cd ~/SimuHome
tag=$1; model=$2; iters=$3; seed0=$4; lr=${5:-5e-5}; G=${6:-8}
N=48; shards=3; per=$(( N / shards ))
for it in $(seq 1 $iters); do
  name=${tag}_p$((it-1)); lo=$(( seed0 + (it-1)*N ))
  echo "[$(date +%T)] iter $it: serving $model as $name"
  bash scripts/serve.sh "$model" "$name" || exit 1
  for j in $(seq 1 $G); do for k in $(seq 1 $shards); do
    a=$(( lo + (k-1)*per )); b=$(( a + per - 1 ))
    specs/run_policy.sh ${tag}i${it}_j${j}_s${k} react feasible $a $b data/train_episodes $name 1.0 $(( it*1000 + j*10 + k )) 50 1 &
    sleep 1
  done; done; wait
  echo "[$(date +%T)] iter $it: rollouts done"
  export PATH=$HOME/.local/bin:$PATH
  uv run python scripts/build_rl.py data/${tag}_iter$it.jsonl "traces/${tag}i${it}_*.jsonl" $(( G / 2 )) | tee -a ~/logs/${tag}_stats.log
  pkill -f "[b]in/vllm serve"; sleep 12
  ~/vllm-env/.venv/bin/python scripts/train_seq.py data/${tag}_iter$it.jsonl ckpt/${tag}_i$it 1 $lr "$model" > ~/logs/${tag}_train_i$it.log 2>&1
  model=$HOME/SimuHome/ckpt/${tag}_i${it}_merged
  echo "[$(date +%T)] iter $it: trained -> $model"
done
echo DONE > ~/logs/${tag}.done
