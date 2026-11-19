#!/bin/bash
# usage: run_teacher.sh <pass_tag> <shard 1..12> <temperature> <seed_base> <ep_dir> <lo_base> <n_per_shard> [model]
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
tag=$1; k=$2; temp=$3; sb=$4; dir=$5; base=$6; n=$7
lo=$(( base + (k-1)*n )); hi=$(( lo + n - 1 )); id=${tag}_s$k
sed -e "s|id: teacher_test|id: $id|" -e "s|dir: .*|dir: $dir|" -e "s|seed: \"1001-1003\"|seed: \"$lo-$hi\"|" scripts/specs/teacher_test.yaml > scripts/specs/$id.yaml
sleep $(( (k-1)*2 ))
EVAL_CHECKPOINT_STRIDE=50 LLM_MAX_TOKENS=4096 LLM_REASONING_EFFORT=low LLM_TEMPERATURE=$temp LLM_SEED=$((sb+k)) LLM_TRACE_FILE=traces/$id.jsonl uv run simuhome eval-start --spec scripts/specs/$id.yaml > ~/logs/$id.log 2>&1
