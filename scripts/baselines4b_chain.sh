#!/bin/bash
# Zero-shot ReAct baselines, one model at a time (full GPU): Qwen3-4B then Llama-3.2-3B, QT4-1/2/3 feasible x 50.
cd ~/SimuHome
for spec in "Qwen/Qwen3-4B qwen3-4b base_q4b" "unsloth/Llama-3.2-3B-Instruct llama32-3b base_l3b"; do
  set -- $spec
  pkill -f "[b]in/vllm serve"; sleep 8
  scripts/serve2.sh $1 $2 8001 0.85 || continue
  specs/run_eval_splits.sh $3 $2 8001
  echo "[$(date +%T)] $3 done" >> ~/logs/baselines4b.log
done
echo DONE > ~/logs/baselines4b.done
