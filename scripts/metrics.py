"""S, St, Rbar (Eq. 1) per split. usage: metrics.py <tag> <model> [qts] [--epdir DIR]  (reads experiments/<tag>_<qt>_s*/<model>/)"""
import glob, json, math, os, sys
from datetime import datetime
sys.path.insert(0, ".")
from src.agents.tools import TOOL_REGISTRY
from src.pipelines.episode_evaluation.common import is_subset
F = "%Y-%m-%d %H:%M:%S"
ALPHA = 0.5

def valid_turn(text):
    try:
        t = text.strip()
        d = json.loads(t[t.find("{"): t.rfind("}") + 1])
        ai = d.get("action_input") or {}
        if isinstance(ai, str): ai = json.loads(ai) if ai else {}
        return isinstance(ai, dict) and isinstance(d.get("action"), str) and d["action"] in TOOL_REGISTRY
    except Exception:
        return False

def episode_metrics(d, ep, qt, time_term=False):
    er = d.get("evaluation_result", {}); succ = er.get("score") == 1
    tick = float(ep["initial_home_config"].get("tick_interval", 0.1)); base = datetime.strptime(ep["initial_home_config"]["base_time"], F)
    inv = d.get("tools_invoked", [])
    req = ep["eval"]["required_actions"]
    r_req = (sum(any(i["tool"] == r["tool"] and is_subset(r["params"], i.get("params") or {}) for i in inv) for r in req) / len(req)) if req else 1.0
    raws = d.get("raw_responses") or []
    r_valid = (sum(valid_turn(x) for x in raws) / len(raws)) if raws else 0.0
    goals = ep["eval"]["goals"]
    ge = er.get("goals_eval") or []
    r_goal = (sum(1 for g in ge if g.get("satisfied")) / len(goals)) if (ge and goals) else (1.0 if succ else 0.0)
    wf = []
    for i in inv:
        if i["tool"] == "schedule_workflow":
            p = i.get("params") or {}
            try: t0 = (datetime.strptime(p.get("start_time", ""), F) - base).total_seconds()
            except Exception: continue
            wf.append((t0, {(s.get("args") or {}).get("device_id") for s in p.get("steps", []) if isinstance(s, dict)}))
    errs, rts = [], []
    for g in goals:
        gold = g["when"]["at_tick"] * tick; delta = g["when"]["tolerance_ticks"] * tick; sigma = max(120.0, 0.2 * gold)
        devs = {t["device_id"] for t in g["targets"]}
        c = [abs(t0 - gold) for t0, ds in wf if ds & devs]
        e = min(c) if c else float("inf"); errs.append(e)
        rts.append(math.exp(-max(0.0, e - delta) / sigma) if c else 0.0)
    r_time = sum(rts) / len(rts) if rts else 0.0
    if qt == "qt4-1" or time_term: dense = 0.1 * r_req + 0.1 * r_valid + 0.4 * r_goal + 0.4 * r_time
    else: dense = (0.1 * r_req + 0.1 * r_valid + 0.4 * r_goal) / 0.6
    strict = succ and all(e <= 60 for e in errs)
    return {"S": int(succ), "St": int(strict), "R": float(succ) + ALPHA * dense, "r_req": r_req, "r_valid": r_valid, "r_goal": r_goal, "r_time": r_time}

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; tag, model = args[0], args[1]
    qts = args[2].split(",") if len(args) > 2 else ["qt4-1", "qt4-2", "qt4-3"]
    epdir = sys.argv[sys.argv.index("--epdir") + 1] if "--epdir" in sys.argv else "data/benchmark"
    out = {}
    for qt in qts:
        n_exp = int(os.environ.get("NEXP", 0)) or len(glob.glob("%s/%s_feasible_seed_*.json" % (epdir, qt))); rows = []
        pick = {}
        for f in sorted(glob.glob("experiments/%s_%s_*/%s/*seed_*.json" % (tag, qt, model)), key=os.path.getmtime):
            seed = int(f.split("seed_")[1].split(".")[0]); er0 = json.load(open(f)).get("evaluation_result", {})
            infra = er0.get("error_type") in ("Simulator Unavailable", "Network Error", "Fast Forward Failure")
            if seed not in pick or not infra: pick[seed] = f  # prefer a non-infrastructure result, latest first
        for seed, f in pick.items():
            d = json.load(open(f))
            ep = json.load(open("%s/%s_feasible_seed_%d.json" % (epdir, qt, seed))); rows.append(episode_metrics(d, ep, qt))
        S = sum(r["S"] for r in rows); St = sum(r["St"] for r in rows); R = sum(r["R"] for r in rows) / max(n_exp, 1)
        lo, hi = wilson(S, n_exp)
        out[qt] = {"n_done": len(rows), "n_exp": n_exp, "S": S, "St": St, "Rbar": R, "S_ci": [lo, hi],
                   "components": {k: sum(r[k] for r in rows) / max(len(rows), 1) for k in ("r_req", "r_valid", "r_goal", "r_time")}}
        print("%-6s %s n=%d/%d  S=%d St=%d Rbar=%.3f  S 95%% CI [%.2f, %.2f]  comps=%s" % (qt, tag, len(rows), n_exp, S, St, R, lo, hi, {k: round(v, 2) for k, v in out[qt]["components"].items()}))
    json.dump(out, open("results/metrics_%s.json" % tag, "w"), indent=1)
