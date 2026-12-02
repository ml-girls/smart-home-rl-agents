#!/bin/bash
#SBATCH --job-name=gen-data
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=gen_data_%A_%a.out

set -e
cd ~/SimuHome

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

DATASETS=(train2 dev)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}

.venv/bin/simuhome episode-resume \
    --resume "data/generated/$DATASET"
