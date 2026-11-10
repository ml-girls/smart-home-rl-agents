#!/bin/bash
# iter1 update (1 epoch) on the rollouts already collected, then one more full GRPO iteration from the result
cd ~/SimuHome
~/vllm-env/.venv/bin/python scripts/train_seq.py data/grpo_iter1.jsonl ckpt/grpo_i1 1 5e-5 $HOME/SimuHome/ckpt/sft_v1_merged > ~/logs/grpo_train_i1.log 2>&1
echo "[$(date +%T)] iter1 trained" >> ~/logs/grpo_loop.log
scripts/grpo_loop.sh grpoB $HOME/SimuHome/ckpt/grpo_i1_merged 1 1049 5e-5 8 >> ~/logs/grpo_loop.log 2>&1
echo DONE > ~/logs/grpo_chain.done
