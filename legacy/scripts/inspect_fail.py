import json, glob, collections, sys
prefix, model = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(f"experiments/{prefix}*/{model}/*seed_*.json")):
    d = json.load(open(f)); seed = int(f.split("seed_")[1].split(".")[0])
    ep = json.load(open("data/benchmark/qt4-1_feasible_seed_%d.json" % seed)); rows.append((seed, d, ep))
dt_ok = collections.Counter(); dt_tot = collections.Counter()
for seed, d, ep in rows:
    ge = {g["goal_index"]: g["satisfied"] for g in d["evaluation_result"].get("goals_eval", [])}
    for i, g in enumerate(ep["eval"]["goals"]):
        for t in g["targets"]:
            dt_tot[t["device_type"]] += 1; dt_ok[t["device_type"]] += bool(ge.get(i))
print({k: "%d/%d" % (dt_ok[k], dt_tot[k]) for k in dt_tot})
shown = 0
for seed, d, ep in rows:
    er = d["evaluation_result"]
    if er.get("score") == 1 or not er.get("goals_eval"): continue
    bad = [g["goal_index"] for g in er["goals_eval"] if not g["satisfied"]]
    gi = bad[0]; g = ep["eval"]["goals"][gi]; t = g["targets"][0]
    want = [(a["attribute"], a["value"]) for a in t["asserts"]]
    print("\n--seed %d goal%d want: %s %s at +%smin" % (seed, gi, t["device_id"], want, g["when"]["at_minutes"]))
    for s in d["steps"]:
        if s["action"] == "schedule_workflow":
            print("   agent:", json.dumps(s["action_input"])[:420]); break
    shown += 1
    if shown >= 6: break
