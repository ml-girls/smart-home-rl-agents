#!/bin/bash
cd ~/SimuHome
pkill -f "[b]in/vllm serve"; sleep 10
# 1) GRPO (fixed reward, lr 2e-5) from SFT on the SFT-policy rollouts
~/vllm-env/.venv/bin/python scripts/train_seq.py data/grpoF_iter1.jsonl ckpt/grpoF_i1 1 2e-5 $HOME/SimuHome/ckpt/sft_v1_merged > ~/logs/grpoF_train.log 2>&1
echo "[$(date +%T)] grpoF trained" >> ~/logs/final_chain.log
bash scripts/serve.sh $HOME/SimuHome/ckpt/grpoF_i1_merged grpoF >> ~/logs/final_chain.log 2>&1
specs/run_eval_model.sh grpoF grpoF react >> ~/logs/final_chain.log 2>&1
echo "[$(date +%T)] grpoF eval done" >> ~/logs/final_chain.log
# 2) SFT-more control: SFT on all 122 teacher records
pkill -f "[b]in/vllm serve"; sleep 10
~/vllm-env/.venv/bin/python scripts/train_seq.py data/sft_v2.jsonl ckpt/sft_v2 3 1e-4 > ~/logs/sft_v2_train.log 2>&1
echo "[$(date +%T)] sft_v2 trained" >> ~/logs/final_chain.log
bash scripts/serve.sh $HOME/SimuHome/ckpt/sft_v2_merged sft_v2 >> ~/logs/final_chain.log 2>&1
specs/run_eval_model.sh sft2 sft_v2 react >> ~/logs/final_chain.log 2>&1
echo "[$(date +%T)] sft_v2 eval done" >> ~/logs/final_chain.log
echo DONE > ~/logs/final_chain.done
