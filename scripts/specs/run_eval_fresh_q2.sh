#!/bin/bash
# usage: run_eval_splits.sh <tag> <served_name> <port> [qts]  -- feasible benchmark (all 50 files/split), ReAct, official stride 1.
# One split at a time (5 shards); then re-runs any episode that hit an infrastructure error (not a model failure).
cd ~/SimuHome
tag=$1; model=$2; port=$3; qts=${4:-"qt4-1 qt4-2 qt4-3"}
for qt in $qts; do
  seeds=($(ls data/test_q2_fresh/${qt}_feasible_seed_*.json | sed -E "s/.*seed_([0-9]+).json/\1/" | sort -n))
  for sh in 0 1 2 3 4; do
    chunk=$(printf "%s," "${seeds[@]:$((sh*10)):10}"); chunk=${chunk%,}
    SEEDS=$chunk QT=$qt PORT=$port scripts/specs/run_policy.sh ${tag}_${qt}_s$((sh+1)) react feasible 0 0 data/test_q2_fresh $model 0.0 - 1 1 &
    sleep 8
  done; wait
  for round in 1 2; do
    bad=$(python3 scripts/infra_failed.py "experiments/${tag}_${qt}_*/${model}" | tr "\n" "," | sed "s/,$//")
    [ -z "$bad" ] && break
    echo "[$(date +%T)] $tag $qt rerun infra-failed seeds: $bad" >> ~/logs/evalsplits.log
    SEEDS=$bad QT=$qt PORT=$port scripts/specs/run_policy.sh ${tag}_${qt}_rr$round react feasible 0 0 data/test_q2_fresh $model 0.0 - 1 1
  done
done
echo DONE > ~/logs/evalsplits_$tag.done
