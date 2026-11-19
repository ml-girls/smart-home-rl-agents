import json, glob, collections
# (a) device types covered by successful teacher episodes (SFT data) vs all train episodes
succ_q = set(json.loads(l)["query"] for l in open("data/sft_v2.jsonl"))
cov = collections.Counter(); allc = collections.Counter()
for f in glob.glob("data/train_episodes/*.json"):
    ep = json.load(open(f)); types = set(t["device_type"] for g in ep["eval"]["goals"] for t in g["targets"])
    for t in types:
        allc[t] += 1; cov[t] += ep["query"].strip() in succ_q
print("teacher-success episodes per device type (success/all train eps):", {k: "%d/%d" % (cov[k], allc[k]) for k in sorted(allc)})
# (b) SFT-policy rollouts (RL data): per-goal satisfaction by device type
ok = collections.Counter(); tot = collections.Counter()
for f in glob.glob("experiments/grpoi1_j*/grpo_p0/*seed_*.json"):
    d = json.load(open(f)); seed = int(f.split("seed_")[1].split(".")[0])
    ep = json.load(open("data/train_episodes/qt4-1_feasible_seed_%d.json" % seed))
    ge = {g["goal_index"]: g["satisfied"] for g in d["evaluation_result"].get("goals_eval", [])}
    for i, g in enumerate(ep["eval"]["goals"]):
        for t in g["targets"]:
            tot[t["device_type"]] += 1; ok[t["device_type"]] += bool(ge.get(i))
print("rollout goal success by device type:", {k: "%.2f(%d)" % (ok[k] / tot[k], tot[k]) for k in sorted(tot)})
# (c) outcome of the scheduled workflow tool calls in a failing freezer / dimmable episode
for seed in (4, 1):
    for f in glob.glob("experiments/sft1_react_qt4-1_feasible_s*/sft_v1/qt4-1_feasible_seed_%d.json" % seed):
        d = json.load(open(f)); print("\nseed", seed, "tools_invoked outcomes:")
        for t in d.get("tools_invoked", [])[-4:]: print("  ", t["tool"], json.dumps(t.get("params"))[:140], "->", json.dumps(t.get("outcome"))[:140])
        for s in d["steps"]:
            if s["action"] == "schedule_workflow": print("   obs:", str(s.get("observation"))[:260]); break
