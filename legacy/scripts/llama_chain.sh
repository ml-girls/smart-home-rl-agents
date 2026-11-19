#!/bin/bash
# Llama-3.2-3B zero-shot baseline; runs last (GPU needed by SFT/RL first). Waits for ~/logs/rl4b_main.done
cd ~/SimuHome
while [ ! -f ~/logs/rl4b_main.done ]; do sleep 60; done
pkill -f "[b]in/vllm serve"; sleep 10
scripts/serve2.sh unsloth/Llama-3.2-3B-Instruct llama32-3b 8001 0.85 && specs/run_eval_splits.sh base_l3b llama32-3b 8001
echo DONE > ~/logs/llama.done
