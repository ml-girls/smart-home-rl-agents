#!/bin/bash
#SBATCH --job-name=simuhome-vllm
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=vllm_setup_%j.out

set -e
export PATH="$HOME/.local/bin:$PATH"

export UV_CONCURRENT_DOWNLOADS=1
export UV_CONCURRENT_INSTALLS=1
export UV_CONCURRENT_BUILDS=1
export RAYON_NUM_THREADS=1
export UV_CACHE_DIR=/data/user_data/$USER/simuhome/uv-cache

mkdir -p ~/vllm-env
cd ~/vllm-env

[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python vllm

.venv/bin/python -c "import vllm; print(vllm.__version__)"
