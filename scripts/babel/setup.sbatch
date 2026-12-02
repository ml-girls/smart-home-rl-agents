#!/bin/bash
#SBATCH --job-name=simuhome-setup
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=setup_%j.out

cd ~/SimuHome

export PATH="$HOME/.local/bin:$PATH"
export UV_CONCURRENT_DOWNLOADS=1
export UV_CONCURRENT_BUILDS=1
export UV_CONCURRENT_INSTALLS=1
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

bash scripts/babel/setup_babel.sh
