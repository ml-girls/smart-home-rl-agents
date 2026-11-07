#!/usr/bin/env bash
# Run one SimuHome eval spec as N parallel shards over a seed range.
#
#   scripts/run_sharded.sh <spec.yaml> <first_seed> <last_seed> <n_shards>
#
# Each shard is its own `simuhome eval-start` process with run.id=<id>_shard<k>
# and a contiguous slice of seeds. Each process starts its own simulator on an
# OS-assigned free port, so shards never share a simulator. Re-running the same
# command resumes: shards whose run dir exists use `eval-resume`, which skips
# seeds that already have a valid (score >= 0) result.
#
# Teacher-only prompt hint (off by default):
#   SIMUHOME_TEACHER_HINT=1 SIMUHOME_ERROR_DETAIL=1 scripts/run_sharded.sh ...
# Paths in the spec are relative to the SimuHome repo (SIMUHOME_DIR, default ../SimuHome-main).
set -euo pipefail

[ $# -eq 4 ] || { sed -n 2,14p "$0"; exit 2; }
SIM="${SIMUHOME_DIR:-$(cd "$(dirname "$0")/../../SimuHome-main" && pwd)}"
SPEC="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$SIM"

# Write per-shard specs; print "<run_dir> <spec_path>" per shard.
SHARDS=$(uv run python - "$SPEC" "$2" "$3" "$4" <<'EOF'
import sys, yaml
from pathlib import Path
spec_path, first, last, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
spec = yaml.safe_load(open(spec_path))
base_id, root = spec["run"]["id"], spec["run"]["output_root"]
seeds = list(range(first, last + 1))
out = Path(root) / "shard_specs"
out.mkdir(parents=True, exist_ok=True)
for k in range(n):
    chunk = seeds[k * len(seeds) // n:(k + 1) * len(seeds) // n]
    if not chunk:
        continue
    spec["run"]["id"] = f"{base_id}_shard{k}"
    spec["episode"]["seed"] = f"{chunk[0]}-{chunk[-1]}"
    p = out / f"{spec['run']['id']}.yaml"
    yaml.safe_dump(spec, open(p, "w"), sort_keys=False)
    print(Path(root) / spec["run"]["id"], p)
EOF
)

mkdir -p experiments/shard_logs
pids=()
while read -r run_dir spec; do
  name=$(basename "$run_dir")
  log="experiments/shard_logs/$name.log"
  echo "[$(date +%T)] hint=${SIMUHOME_TEACHER_HINT:-0} detail=${SIMUHOME_ERROR_DETAIL:-0}" >>"$log"
  if [ -d "$run_dir" ]; then
    uv run simuhome eval-resume --resume "$run_dir" >>"$log" 2>&1 &
  else
    uv run simuhome eval-start --spec "$spec" >>"$log" 2>&1 &
  fi
  pids+=($!)
  echo "$name pid=$! log=$SIM/$log"
  sleep 3  # stagger simulator start-up / port allocation
done <<<"$SHARDS"

rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "all shards done (rc=$rc)"
exit $rc
