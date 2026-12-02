#!/bin/bash
#SBATCH --job-name=merge-sft
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=merge_%j.out

set -e
cd ~/SimuHome

export RUN_ROOT=/data/user_data/$USER/simuhome
export HF_HOME=$RUN_ROOT/hf

.train-venv/bin/python - <<'PY'
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen3-4B"
out = os.environ["RUN_ROOT"] + "/ckpt/sft4b_paper_merged"

model = AutoModelForCausalLM.from_pretrained(
    base, torch_dtype=torch.bfloat16
).cuda()

model = PeftModel.from_pretrained(
    model, "ckpt/sft4b_paper"
)

model = model.merge_and_unload()
model.config.use_cache = True
model.save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)

print("MERGE SUCCESSFUL:", out)
PY
