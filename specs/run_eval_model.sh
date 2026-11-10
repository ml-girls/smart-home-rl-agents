#!/bin/bash
# usage: run_eval_model.sh <tag> <model_name> <strategies: "react hi_agent">   (benchmark seeds 1-50, official stride 1)
cd ~/SimuHome
tag=$1; model=$2; strats=${3:-react}
for strat in $strats; do for case in feasible infeasible; do for sh in 1 2 3 4 5; do
  lo=$(( (sh-1)*10+1 )); hi=$(( sh*10 ))
  specs/run_policy.sh ${tag}_${strat}_qt4-1_${case}_s$sh $strat $case $lo $hi data/benchmark $model 0.0 - 1 0 &
  sleep 4
done; done; wait; done
echo DONE > ~/logs/eval_$tag.done
