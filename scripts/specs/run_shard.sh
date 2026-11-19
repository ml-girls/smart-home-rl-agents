#!/bin/bash
# usage: run_shard.sh <strategy> <case> <shard 1..5>
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
strat=$1; case=$2; sh=$3
lo=$(( (sh-1)*10+1 )); hi=$(( sh*10 ))
id=base_${strat}_qt4-1_${case}_s${sh}
sed -e "s|^  id: .*|  id: $id|" -e "s|name: react|name: $strat|" -e "s|case: feasible|case: $case|" -e "s|seed: \"1-3\"|seed: \"$lo-$hi\"|" scripts/specs/pilot_react_base.yaml > scripts/specs/$id.yaml
sleep $(( (sh-1)*6 ))
uv run simuhome eval-start --spec scripts/specs/$id.yaml > ~/logs/$id.log 2>&1
