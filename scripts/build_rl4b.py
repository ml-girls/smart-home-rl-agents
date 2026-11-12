"""GRPO data with Eq.1 reward, group-normalised advantages and per-turn credit on schedule_workflow turns.
usage: build_rl4b.py out.jsonl <run_glob_prefix> <model_name> <episode_dir> [min_group=4] [kappa=0.5]   (reads traces/<prefix>*.jsonl, experiments/<run>/<model>/)"""
import collections, glob, json, os, statistics as st, sys
from datetime import datetime
sys.path.insert(0, ".")
from scripts.metrics import episode_metrics
QT = os.environ.get("QT", "qt4-1"); TT = os.environ.get("RTIME") == "1"
F = "%Y-%m-%d %H:%M:%S"; MARK = "This is your actual task"
out, prefix, model, epdir = sys.argv[1:5]; min_group = int(sys.argv[5]) if len(sys.argv) > 5 else 4; kappa = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5

def query_of(msgs):
    for m in msgs:
        if m["role"] == "user" and MARK in m["content"]:
            for line in m["content"].splitlines():
                if line.startswith("User Query:"): return line[len("User Query:"):].strip()

def parse(resp):
    try:
        d = json.loads(resp); ai = d.get("action_input"); ai = json.loads(ai) if isinstance(ai, str) and ai else (ai or {})
        return d.get("action"), ai if isinstance(ai, dict) else {}
    except Exception: return None, {}

groups = collections.defaultdict(list); fails = 0
for tf in sorted(glob.glob("traces/%s*.jsonl" % prefix)):
    run = os.path.splitext(os.path.basename(tf))[0]; res = {}
    for g in glob.glob("experiments/%s/%s/*seed_*.json" % (run, model)):
        d = json.load(open(g)); seed = int(g.split("seed_")[1].split(".")[0]); res[d["query"].strip()] = (d, seed)
    eps = collections.defaultdict(list)
    for line in open(tf):
        r = json.loads(line); q = query_of(r["messages"])
        if q: eps[q].append(r)
    for q, calls in eps.items():
        if q not in res: continue
        d, seed = res[q]; er = d["evaluation_result"]
        if er.get("error_type") in ("Simulator Unavailable", "Network Error", "Fast Forward Failure"): fails += 1; continue
        ep = json.load(open("%s/%s_feasible_seed_%d.json" % (epdir, QT, seed))); m = episode_metrics(d, ep, QT, TT)
        # per-turn credit: which goal does each schedule_workflow turn serve, and was it satisfied
        ge = {x["goal_index"]: x["satisfied"] for x in er.get("goals_eval", [])}; base = datetime.strptime(ep["initial_home_config"]["base_time"], F)
        convo = calls[-1]["messages"] + [{"role": "assistant", "content": calls[-1]["response"]}]
        ti = next(i for i, x in enumerate(convo) if x["role"] == "user" and MARK in x["content"])
        turns = [x["content"] for x in convo[ti + 1:] if x["role"] == "assistant"]; credit = []
        for tx in turns:
            a, ai = parse(tx); c = None
            if a == "schedule_workflow" and ge:
                try: t0 = (datetime.strptime(ai.get("start_time", ""), F) - base).total_seconds()
                except Exception: t0 = None
                devs = {(s.get("args") or {}).get("device_id") for s in ai.get("steps", []) if isinstance(s, dict)}
                best = None
                for gi, g in enumerate(ep["eval"]["goals"]):
                    if devs & {t["device_id"] for t in g["targets"]}:
                        e = abs(t0 - g["when"]["at_tick"] * 0.1) if t0 is not None else 1e9
                        if best is None or e < best[0]: best = (e, gi)
                if best is not None and best[1] in ge: c = 1.0 if ge[best[1]] else -1.0
            credit.append(c)
        groups[q].append({"R": m["R"], "S": m["S"], "msgs": calls[-1]["messages"], "resp": calls[-1]["response"], "credit": credit})
rows = []; n_groups = used = 0; allR = []; allS = []
for q, g in groups.items():
    n_groups += 1; rs = [x["R"] for x in g]; allR += rs; allS += [x["S"] for x in g]
    if len(g) < min_group or st.pstdev(rs) < 1e-3: continue
    used += 1; mu, sd = st.mean(rs), st.pstdev(rs)
    for x in g:
        a = max(-3.0, min(3.0, (x["R"] - mu) / (sd + 1e-6)))
        rows.append({"messages": x["msgs"], "response": x["resp"], "adv": a, "turn_adv": [a + kappa * c if c is not None else a for c in x["credit"]], "query": q})
with open(out, "w") as fh:
    for r in rows: fh.write(json.dumps(r) + "\n")
stats = {"groups": n_groups, "used": used, "rollouts": len(allR), "infra_dropped": fails, "mean_R": sum(allR) / max(len(allR), 1), "success": sum(allS) / max(len(allS), 1), "records": len(rows), "data": out}
print(json.dumps(stats)); os.makedirs("results", exist_ok=True); open("results/rl_stats.jsonl", "a").write(json.dumps(stats) + "\n")
