#!/bin/bash
# usage: gen_ep.sh <run_id> <qt> <lo> <hi>   (feasible episodes via Fireworks)
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
id=$1; qt=$2; lo=$3; hi=$4
sed -e "s|id: gen_train_test|id: $id|" -e "s|qt: qt4-1|qt: $qt|" -e "s|seed: \"1001-1003\"|seed: \"$lo-$hi\"|" scripts/specs/gen_train_test.yaml > scripts/specs/$id.yaml
uv run simuhome episode --spec scripts/specs/$id.yaml > ~/logs/$id.log 2>&1
