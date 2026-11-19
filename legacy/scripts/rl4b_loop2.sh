#!/bin/bash
# usage: rl4b_loop.sh <tag> <sft_merged_path> <iters> <pool_lo> [n_eps=24] [G=8]
# Each iteration: serve policy (SFT base + LoRA) -> G rollouts/episode on fresh pool episodes (T=1) -> dev eval (greedy) -> Eq.1 advantages -> PPO-clip+KL update.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH
tag=$1; base=$2; iters=$3; pool=$4; N=${5:-24}; G=${6:-8}
for it in $(seq 1 $iters); do
  prev=ckpt/${tag}_i$((it-1)); name=policy
  pkill -f "[b]in/vllm serve"; sleep 8
  if [ $it -eq 1 ] && [ ! -d $prev ]; then scripts/serve_lora.sh $base sft policy - 8001 0.85 || exit 1; name=sft
  else scripts/serve_lora.sh $base sft policy $HOME/SimuHome/$prev 8001 0.85 || exit 1; fi
  lo=$(( pool + (it-1)*N )); seeds=$(seq -s, $lo $((lo+N-1)))
  echo "[$(date +%T)] it$it rollouts (model=$name seeds $lo..$((lo+N-1)))" >> ~/logs/rl4b.log
  for j in $(seq 1 $G); do
    SEEDS=$seeds QT=qt4-1 PORT=8001 specs/run_policy.sh ${tag}i${it}_j$j react feasible 0 0 data/train2 $name 1.0 $((it*100+j)) 50 1 &
    sleep 4
  done; wait
  dseeds=$(seq -s, 3001 3040)
  SEEDS=$dseeds QT=qt4-1 PORT=8001 specs/run_policy.sh ${tag}i${it}dev_qt4-1_s1 react feasible 0 0 data/dev $name 0.0 - 50 0
  echo "[$(date +%T)] it$it dev: $(uv run python scripts/metrics.py ${tag}i${it}dev $name qt4-1 --epdir data/dev | head -1)" >> ~/logs/rl4b.log
  uv run python scripts/build_rl4b.py data/${tag}_i$it.jsonl ${tag}i${it}_j $name data/train2 $((G/2)) 0.5 >> ~/logs/rl4b.log 2>&1
  pkill -f "[b]in/vllm serve"; sleep 10
  [ -s data/${tag}_i$it.jsonl ] || { echo "no usable groups at it$it" >> ~/logs/rl4b.log; break; }
  LR=${LR:-1e-5} BETA=${BETA:-0.02} ~/vllm-env/.venv/bin/python scripts/grpo_train.py data/${tag}_i$it.jsonl ckpt/${tag}_i$it $base $( [ -d $prev ] && echo $prev || echo - ) > ~/logs/${tag}_train_i$it.log 2>&1
  echo "[$(date +%T)] it$it trained: $(tail -1 ~/logs/${tag}_train_i$it.log | cut -c1-120)" >> ~/logs/rl4b.log
done
echo DONE > ~/logs/rl4b_$tag.done
