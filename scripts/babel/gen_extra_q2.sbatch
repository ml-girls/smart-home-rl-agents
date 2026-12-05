#!/bin/bash
#SBATCH --job-name=gen-extra-q2
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=gen_extra_q2_%j.out

set -eo pipefail
cd ~/SimuHome

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

set -a
source .env
set +a

test -n "${FIREWORKS_API_KEY:-}"

.venv/bin/simuhome episode \
    --spec specs/gen_test_q2_extra.yaml
