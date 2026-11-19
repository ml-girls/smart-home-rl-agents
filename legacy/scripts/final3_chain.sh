#!/bin/bash
# Waits for final2 (GPU free), then SFT on programmatic-expert traces from the base model, quick check, full eval.
cd ~/SimuHome; H=$HOME/SimuHome
while [ ! -f ~/logs/final2.done ]; do sleep 30; done
export PATH=$HOME/.local/bin:$PATH
uv run python scripts/build_sft.py data/sft_oracle.jsonl "traces/oracle_s*.jsonl" >> ~/logs/final3.log 2>&1
name=sft_oracle
[ -f ckpt/${name}_merged/config.json ] || { pkill -f "[b]in/vllm serve"; sleep 8
  ~/vllm-env/.venv/bin/python scripts/train_seq.py data/sft_oracle.jsonl ckpt/$name 2 1e-4 Qwen/Qwen3-1.7B > ~/logs/${name}_train.log 2>&1; }
echo "[$(date +%T)] $name trained" >> ~/logs/final3.log
bash scripts/serve.sh $H/ckpt/${name}_merged $name || exit 1
specs/run_policy.sh quick_$name react feasible 1 10 data/benchmark $name 0.0 - 1 0
echo "[$(date +%T)] quick check $name: $(python3 scripts/summarize.py quick_$name $name | head -3 | tr "\n" " ")" >> ~/logs/final3.log
specs/run_eval_model.sh $name $name react
echo "[$(date +%T)] $name eval done" >> ~/logs/final3.log
echo DONE > ~/logs/final3.done
