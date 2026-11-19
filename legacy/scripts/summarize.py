"""Merge shard runs and print success rate + failure types. usage: summarize.py <run_prefix> [model]"""
import glob, json, sys, collections

prefix = sys.argv[1]
model = sys.argv[2] if len(sys.argv) > 2 else "qwen3-1.7b"
files = sorted(glob.glob(f"experiments/{prefix}*/{model}/*.json"))
files = [f for f in files if "seed_" in f]
c = collections.Counter(); n = 0; ok = 0; err = collections.Counter(); goals = [0, 0]
for f in files:
    d = json.load(open(f)); er = d.get("evaluation_result", {}); n += 1
    s = er.get("score")
    if s == 1: ok += 1
    else: err[er.get("error_type") or "Goals not met"] += 1
    if er.get("total_goals"): goals[0] += er.get("satisfied_goals", 0); goals[1] += er["total_goals"]
print(f"{prefix}: n={n} success={ok} ({100*ok/max(n,1):.1f}%)  goals_met={goals[0]}/{goals[1]}")
for k, v in err.most_common(): print(f"   {v:3d}  {k}")
