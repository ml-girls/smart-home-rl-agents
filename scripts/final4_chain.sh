#!/bin/bash
# GRPO-style from the BASE model (no SFT), run after final3 frees the GPU; shaped reward, then full eval.
cd ~/SimuHome; H=$HOME/SimuHome
while [ ! -f ~/logs/final3.done ]; do sleep 30; done
export SHAPE_REQ=1 NEG_SCALE=0.3
scripts/grpo_loop.sh gonly Qwen/Qwen3-1.7B 1 1001 2e-5 8 >> ~/logs/final4.log 2>&1
name=gonly_i1
bash scripts/serve.sh $H/ckpt/${name}_merged $name || exit 1
specs/run_policy.sh quick_$name react feasible 1 10 data/benchmark $name 0.0 - 1 0
echo "[$(date +%T)] quick check $name: $(python3 scripts/summarize.py quick_$name $name | head -3 | tr "\n" " ")" >> ~/logs/final4.log
specs/run_eval_model.sh $name $name react
echo DONE > ~/logs/final4.done
