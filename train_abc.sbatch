#!/bin/bash
#SBATCH --job-name=grpo-abc
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=grpo_%A_%a.out

set -euo pipefail
cd ~/SimuHome

ROOT=/data/user_data/$USER/simuhome

ARMS=(A B C)
REWARDS=(bin eq1 v2)

ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export REWARD=${REWARDS[$SLURM_ARRAY_TASK_ID]}

export HF_HOME=$ROOT/hf
export WANDB_ENTITY=idlproject
export WANDB_PROJECT=simuhome-rl
export WANDB_MODE=offline
export WANDB_DIR=$HOME/SimuHome
export WANDB_NAME=grpo-${ARM}-seed0

export SEED=0
export LR=5e-5
export BETA=0.02
export CLIP_LO=0.2
export CLIP_HI=0.2
export EPOCHS=2
export ACC=2
export MAX_SEQ=120
export MAX_RECORDS=120
export LOSS_NORM=tokens
export KL_STOP=0.1

export ADV=grpo
export SELECT=random
export POS_BOOST=0
export KAPPA=0

mkdir -p rl_data results "$ROOT/ckpt"

DATA=rl_data/controlled_${ARM}.jsonl

.venv/bin/python scripts/build_rl_recipe.py \
    "$DATA" shared_j sft \
    data/generated/train2/episodes

test "$(wc -l < "$DATA")" -eq 120

export LOG=results/grpo_${ARM}_train.jsonl

.train-venv/bin/python scripts/grpo_train2.py \
    "$DATA" \
    "$ROOT/ckpt/controlled_${ARM}" \
    "$ROOT/ckpt/sft4b_paper_merged" \
    -
