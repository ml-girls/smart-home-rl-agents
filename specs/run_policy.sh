#!/bin/bash
# usage: run_policy.sh <run_id> <strategy> <case> <lo> <hi> <ep_dir> <model_name> <temp|-> <llm_seed|-> <stride> <trace:0|1>
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
id=$1; strat=$2; case=$3; lo=$4; hi=$5; dir=$6; model=$7; temp=$8; seed=$9; stride=${10}; trace=${11}
sed -e "s|^  id: .*|  id: $id|" -e "s|name: react|name: $strat|" -e "s|case: feasible|case: $case|" \
    -e "s|seed: \"1-3\"|seed: \"$lo-$hi\"|" -e "s|dir: data/benchmark|dir: $dir|" -e "s|^  - model: .*|  - model: $model|" \
    specs/pilot_react_base.yaml > specs/$id.yaml
[ "$temp" != "-" ] && export LLM_TEMPERATURE=$temp
[ "$seed" != "-" ] && export LLM_SEED=$seed
[ "$trace" = "1" ] && export LLM_TRACE_FILE=traces/$id.jsonl
export EVAL_CHECKPOINT_STRIDE=$stride
uv run simuhome eval-start --spec specs/$id.yaml > ~/logs/$id.log 2>&1
