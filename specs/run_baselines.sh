#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
for strat in react hi_agent; do for case in feasible infeasible; do
  id=base_${strat}_qt4-1_${case}
  specs/make_spec.sh $id $strat $case qwen3-1.7b
  uv run simuhome eval-start --spec specs/$id.yaml > ~/logs/$id.log 2>&1
done; done
echo ALLDONE > ~/logs/baselines.done
