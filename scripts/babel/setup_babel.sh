#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked --python 3.13
[ -x .train-venv/bin/python ] || uv venv --clear --python 3.12 .train-venv
uv pip install --python .train-venv/bin/python torch 'transformers>=4.57,<5' 'peft>=0.17,<1' accelerate wandb
mkdir -p runs logs ckpt traces ~/logs
grep -qs FIREWORKS_API_KEY .env || echo "FIREWORKS_API_KEY=unused" >> .env   # run_policy.sh sources .env; feasible runs never call the judge
.train-venv/bin/python -c 'import torch, transformers, peft, wandb; print(torch.__version__, transformers.__version__, peft.__version__, wandb.__version__)'
