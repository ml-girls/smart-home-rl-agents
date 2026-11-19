#!/bin/bash
# usage: make_spec.sh <run_id> <strategy> <case> <model> <api_base>
sed -e "s|id: .*|id: $1|" -e "s|name: react|name: $2|" -e "s|case: feasible|case: $3|" -e "s|seed: \"1-3\"|seed: \"1-50\"|" -e "s|max_workers: 2|max_workers: 4|" -e "s|^  - model: .*|  - model: $4|" scripts/specs/pilot_react_base.yaml > scripts/specs/$1.yaml
