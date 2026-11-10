#!/bin/bash
# Re-runnable: skips stages whose outputs already exist. Run: nohup scripts/resume_chain.sh > ~/logs/resume.log 2>&1 &
cd ~/SimuHome; H=$HOME/SimuHome
pkill -f "[b]in/vllm serve"; sleep 5
if [ ! -f ckpt/grpoF_i1_merged/config.json ]; then
  ~/vllm-env/.venv/bin/python scripts/train_seq.py data/grpoF_iter1.jsonl ckpt/grpoF_i1 1 2e-5 $H/ckpt/sft_v1_merged > ~/logs/grpoF_train.log 2>&1
fi
if [ ! -f ~/logs/eval_grpoF.done ]; then
  bash scripts/serve.sh $H/ckpt/grpoF_i1_merged grpoF && specs/run_eval_model.sh grpoF grpoF react
fi
if [ ! -f ckpt/sft_v2_merged/config.json ]; then
  pkill -f "[b]in/vllm serve"; sleep 10
  ~/vllm-env/.venv/bin/python scripts/train_seq.py data/sft_v2.jsonl ckpt/sft_v2 3 1e-4 > ~/logs/sft_v2_train.log 2>&1
fi
if [ ! -f ~/logs/eval_sft2.done ]; then
  bash scripts/serve.sh $H/ckpt/sft_v2_merged sft_v2 && specs/run_eval_model.sh sft2 sft_v2 react
fi
echo DONE > ~/logs/final_chain.done
