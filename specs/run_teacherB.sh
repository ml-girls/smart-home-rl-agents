#!/bin/bash
# usage: run_teacher.sh <shard 1..12>   (25 seeds each from 1001)
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
k=$1; lo=$(( 1001 + (k-1)*25 )); hi=$(( lo + 24 ))
id=teacherB_s$k
sed -e "s|id: teacher_test|id: $id|" -e "s|dir: .*|dir: data/train_episodes|" -e "s|seed: \"1001-1003\"|seed: \"$lo-$hi\"|" specs/teacher_test.yaml > specs/$id.yaml
sleep $(( (k-1)*3 ))
LLM_MAX_TOKENS=4096 LLM_REASONING_EFFORT=low LLM_TEMPERATURE=0.8 LLM_SEED=$((100+k)) LLM_TRACE_FILE=traces/teacherB_s$k.jsonl uv run simuhome eval-start --spec specs/$id.yaml > ~/logs/$id.log 2>&1
