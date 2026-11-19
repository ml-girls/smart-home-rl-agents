#!/bin/bash
cd ~/SimuHome
for strat in react hi_agent; do for case in feasible infeasible; do for sh in 1 2 3 4 5; do echo "$strat $case $sh"; done; done; done \
  | xargs -P 5 -L 1 specs/run_shard.sh
echo ALLDONE > ~/logs/baselines.done
