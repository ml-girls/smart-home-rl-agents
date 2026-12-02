#!/bin/bash
#SBATCH --job-name=simuhome-sft
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
TRAIN_PYTHON="${TRAIN_PYTHON:-$SLURM_SUBMIT_DIR/.train-venv/bin/python}"
RUN_ROOT="${RUN_ROOT:-$SLURM_SUBMIT_DIR/runs}"
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="${HF_HOME:-$RUN_ROOT/hf}"
export WANDB_DIR="$RUN_ROOT/wandb"
export WANDB_CACHE_DIR="$RUN_ROOT/wandb-cache"
export WANDB_DATA_DIR="$RUN_ROOT/wandb-data"
export WANDB_CONFIG_DIR="$RUN_ROOT/wandb-config"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-simuhome-rl}"
export ACC=1 LR_DECAY=0 SEED="${SEED:-0}"
export WANDB_NAME="${WANDB_NAME:-sft-paper-seed${SEED}-${SLURM_JOB_ID}}"
mkdir -p "$HF_HOME" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_CONFIG_DIR" "$RUN_ROOT/ckpt"
nvidia-smi
"$TRAIN_PYTHON" -c 'import torch, transformers, peft, wandb; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, peft.__version__, wandb.__version__)'
"$TRAIN_PYTHON" scripts/train_seq_wandb.py outputs/data/sft_v2.jsonl "${OUT:-$RUN_ROOT/ckpt/$WANDB_NAME}" 3 5e-5 Qwen/Qwen3-4B
