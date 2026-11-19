import json, glob, collections
c = collections.Counter(); n = 0
for f in sorted(glob.glob("experiments/sft1_react_qt4-1_feasible_s*/sft_v1/*seed_*.json")):
    d = json.load(open(f)); er = d["evaluation_result"]
    if er.get("score") == 1 or not er.get("goals_eval"): continue
    seed = int(f.split("seed_")[1].split(".")[0]); ep = json.load(open("data/benchmark/qt4-1_feasible_seed_%d.json" % seed)); n += 1
    want = set(t["device_id"] for g in ep["eval"]["goals"] for t in g["targets"])
    used = set(); http_err = False
    for t in d.get("tools_invoked", []):
        if t["tool"] == "schedule_workflow":
            if not t.get("outcome", {}).get("ok"): http_err = True
            for s in (t.get("params") or {}).get("steps", []):
                used.add((s.get("args") or {}).get("device_id"))
    c["http_error_on_schedule"] += http_err
    c["missing_target_device"] += bool(want - used)
    c["wrong_extra_device"] += bool(used - want)
    c["all_devices_hit_but_fail(param/command/time)"] += (not (want - used)) and not http_err
print("failing episodes:", n, dict(c))
