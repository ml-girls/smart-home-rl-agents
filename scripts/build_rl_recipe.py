"""Recipe-driven GRPO data builder over a shared rollout pool (reads traces/<prefix>*.jsonl, experiments/<run>/<model>/).
usage: build_rl_recipe.py out.jsonl <run_prefix> <model_name> <episode_dir>
env: REWARD=eq1|bin|v2|v2g (v2g = early-gated v2: any goal scheduled >60 s early -> 0, else 1.5 St + 0.5 dense_v2)  ADV=grpo|dr|rloo  KAPPA (turn credit)  SELECT=random|informative|hard|mid
     POS_BOOST (added to advantage of successful rollouts)  MAX_RECORDS  MIN_GROUP  QT  RTIME"""
import collections, glob, json, os, random, re, statistics as st, sys
from datetime import datetime
sys.path.insert(0, ".")
from scripts.metrics import episode_metrics
E = os.environ.get
QT = E("QT", "qt4-1"); TT = E("RTIME") == "1"
REWARD = E("REWARD", "eq1"); ADV = E("ADV", "grpo"); KAPPA = float(E("KAPPA", "0")); SELECT = E("SELECT", "random")
POS = float(E("POS_BOOST", "0")); CAP = int(E("MAX_RECORDS", "120")); MING = int(E("MIN_GROUP", "4"))
F = "%Y-%m-%d %H:%M:%S"; MARK = "This is your actual task"
out, prefix, model, epdir = sys.argv[1:5]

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
        ep = json.load(open("%s/%s_feasible_seed_%d.json" % (epdir, QT, seed)))
        if REWARD in ("v2", "v2g"):
            from scripts.reward_v2 import reward_v2  # timing-aware reward (R = S + 0.5 St + 0.5 dense_v2)
            m = reward_v2(d, ep, QT)
            if REWARD == "v2g":
                from scripts.timing_audit import signed_errors
                m["R"] = 0.0 if any(e is not None and e < -60 for e in signed_errors(d, ep)) else 1.5 * m["St"] + (m["R"] - m["S"] - 0.5 * m["St"])
        else: m = episode_metrics(d, ep, QT, TT)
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
        groups[q].append({"R": m["R"], "S": float(m["S"]), "msgs": calls[-1]["messages"], "resp": calls[-1]["response"], "credit": credit})

norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
blocked = {norm(json.load(open(f))["query"]) for d in ("data/benchmark", "data/dev") for f in glob.glob(d + "/*.json")}
leaks = [q for q in groups if norm(q) in blocked]
if leaks: sys.exit("LEAK GUARD: %d training queries also appear in benchmark/dev, e.g. %r" % (len(leaks), leaks[0][:80]))

cands = []; allR = []; allS = []
for q, g in groups.items():
    allR += [x["R"] for x in g]; allS += [x["S"] for x in g]
    if len(g) < MING: continue
    rs = [x["S"] if REWARD == "bin" else x["R"] for x in g]; mu, sd = st.mean(rs), st.pstdev(rs); inf = sd >= 1e-3
    if not inf: advs = [0.0] * len(g)
    elif ADV == "grpo": advs = [max(-3.0, min(3.0, (r - mu) / (sd + 1e-6))) for r in rs]
    elif ADV == "dr": advs = [r - mu for r in rs]
    else: advs = [r - (sum(rs) - r) / (len(rs) - 1) for r in rs]  # rloo
    cands.append({"q": q, "g": g, "advs": advs, "inf": inf, "p": sum(x["S"] for x in g) / len(g)})
random.Random(0).shuffle(cands)
if SELECT == "informative": cands = [c for c in cands if c["inf"]]
elif SELECT == "hard": cands = sorted([c for c in cands if c["inf"]], key=lambda c: c["p"])
elif SELECT == "mid": cands = sorted([c for c in cands if c["inf"]], key=lambda c: abs(c["p"] - 0.5))

rows = []; used = 0
for c in cands:
    if len(rows) + len(c["g"]) > CAP: continue
    used += c["inf"]
    for x, a in zip(c["g"], c["advs"]):
        a += POS * x["S"]
        row = {"messages": x["msgs"], "response": x["resp"], "adv": a, "query": c["q"]}
        if KAPPA > 0: row["turn_adv"] = [a + KAPPA * cr if cr is not None else a for cr in x["credit"]]
        rows.append(row)
with open(out, "w") as fh:
    for r in rows: fh.write(json.dumps(r) + "\n")
stats = {"out": out, "pool": prefix, "groups": len(groups), "informative_used": used, "records": len(rows), "infra_dropped": fails,
         "pool_mean_R": sum(allR) / max(len(allR), 1), "pool_success": sum(allS) / max(len(allS), 1),
         "recipe": {k: E(k) for k in ("REWARD", "ADV", "KAPPA", "SELECT", "POS_BOOST") if E(k) is not None}}
print(json.dumps(stats)); os.makedirs("results", exist_ok=True); open("results/rl_recipe_stats.jsonl", "a").write(json.dumps(stats) + "\n")
