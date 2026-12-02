#!/bin/bash
# usage: run_policy.sh <run_id> <strategy> <case> <lo> <hi> <ep_dir> <model_name> <temp|-> <llm_seed|-> <stride> <trace:0|1>
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
id=$1; strat=$2; case=$3; lo=$4; hi=$5; dir=$6; model=$7; temp=$8; seed=$9; stride=${10}; trace=${11}
sed -e "s|^  id: .*|  id: $id|" -e "s|name: react|name: $strat|" -e "s|case: feasible|case: $case|" \
    -e "s|seed: \"1-3\"|seed: \"${SEEDS:-$lo-$hi}\"|" -e "s|dir: data/benchmark|dir: $dir|" -e "s|^  - model: .*|  - model: $model|" \
    -e "s|qt: qt4-1|qt: ${QT:-qt4-1}|" -e "s|127.0.0.1:8001|127.0.0.1:${PORT:-8001}|g" scripts/specs/pilot_react_base.yaml > scripts/specs/$id.yaml
[ "$temp" != "-" ] && export LLM_TEMPERATURE=$temp
[ "$seed" != "-" ] && export LLM_SEED=$seed
[ "$trace" = "1" ] && export LLM_TRACE_FILE=traces/$id.jsonl
export EVAL_CHECKPOINT_STRIDE=$stride
export LLM_MAX_TOKENS=${LLM_MAX_TOKENS:-1024}  # per-step output cap, same protocol for every model
if [ -x .venv/bin/simuhome ]; then
  .venv/bin/simuhome eval-start --spec scripts/specs/$id.yaml > ~/logs/$id.log 2>&1
else
  uv run simuhome eval-start --spec scripts/specs/$id.yaml > ~/logs/$id.log 2>&1
fi
