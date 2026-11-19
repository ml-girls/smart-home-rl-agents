#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/SimuHome; set -a; . ./.env; set +a
sh=$1; lo=$(( 1001 + (sh-1)*60 )); hi=$(( lo + 59 ))
sed -e "s|id: gen_train_test|id: gen_train_s$sh|" -e "s|seed: \"1001-1003\"|seed: \"$lo-$hi\"|" scripts/specs/gen_train_test.yaml > scripts/specs/gen_train_s$sh.yaml
uv run simuhome episode --spec scripts/specs/gen_train_s$sh.yaml > ~/logs/gen_train_s$sh.log 2>&1
