#!/bin/bash
set -euo pipefail
tag=$1
model=$2
port=$3
qt=$4

for round in 1 2 3; do
    missing=$(.venv/bin/python - "$tag" "$model" "$qt" <<'PY'
import json
import sys
from pathlib import Path

tag, model, qt = sys.argv[1:]

expected = {
    int(p.stem.rsplit("_", 1)[1])
    for p in Path("data/test_q2_fresh").glob(f"{qt}_feasible_seed_*.json")
}
assert len(expected) == 50

done = set()
for p in Path("experiments").glob(f"{tag}_{qt}_*/{model}/*seed_*.json"):
    d = json.loads(p.read_text())
    e = d["evaluation_result"]
    infra = (
        e.get("error_type") in (
            "Simulator Unavailable", "Network Error",
            "Fast Forward Failure"
        )
        or (
            e.get("error_category") == "infra"
            and "explicit finish" not in str(e.get("detail"))
        )
    )
    if e.get("error_type") == "Context Overflow":
        infra = False
    if not infra:
        done.add(int(p.stem.rsplit("_", 1)[1]))

print(",".join(map(str, sorted(expected - done))))
PY
)
    [ -z "$missing" ] && break
    echo "Recovering seeds: $missing"

    SEEDS=$missing QT=$qt PORT=$port \
        scripts/specs/run_policy.sh \
        "${tag}_${qt}_resume_${SLURM_JOB_ID}_$(date +%s)_${round}" \
        react feasible 0 0 data/test_q2_fresh \
        "$model" 0.0 - 1 1
done
