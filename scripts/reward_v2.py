"""Timing-aware reward v2 and an offline comparison of rewards on rollout groups.

  R_v2 = S + 0.5 * St + 0.5 * dense_v2
  dense_v2 = max(0, 0.1 r_req + 0.1 r_valid + 0.4 r_goal + 0.4 r_time_v2 - 0.1 * n_extra)

S, St, r_req, r_valid, r_goal are exactly metrics.episode_metrics. Changes vs Eq. 1:
  * St bonus: on-time success (R in [1.5, 2]) > loophole success (S=1, St=0; R in [1, 1.5]) > any failure (R <= 0.5).
  * r_time_v2 is asymmetric: an EARLY start decays 3x faster than a late one (sigma/3), because an early persistent
    state is exactly what the evaluator's window check lets through. It is computed on every split (no RTIME switch).
  * n_extra = scheduled workflows that are not the closest match for any (goal, target device): duplicates or
    unrelated workflows. This removes the gain from scheduling the same action at several times.

usage (offline comparison over rollout groups, CPU only):
  reward_v2.py groups [--epdir data/train2] "RUN_GLOB" [...]
    RUN_GLOB matches per-episode result dirs of one rollout pool, e.g. "experiments/ppool0_j*/sft"; rollouts of the
    same (split, seed) form one group. Prints pass@k for S and St (k = 1, 2, 4, 8) and, per reward (bin / eq1 / v2):
    informative groups, and the mean group-normalised advantage of on-time successes, loophole successes and failures.
"""
import collections, glob, json, math, os, statistics as st, sys
from datetime import datetime
sys.path.insert(0, ".")
from scripts.metrics import episode_metrics

F = "%Y-%m-%d %H:%M:%S"
EARLY_SHARPNESS, EXTRA_PEN = 3.0, 0.1


def reward_v2(d, ep, qt):
    m = episode_metrics(d, ep, qt)
    hc = ep["initial_home_config"]; tick = float(hc.get("tick_interval", 0.1)); base = datetime.strptime(hc["base_time"], F)
    wf = []
    for i in d.get("tools_invoked", []):
        if i["tool"] != "schedule_workflow": continue
        p = i.get("params") or {}
        try: t0 = (datetime.strptime(p.get("start_time", ""), F) - base).total_seconds()
        except Exception: continue
        wf.append((t0, {(s.get("args") or {}).get("device_id") for s in p.get("steps", []) if isinstance(s, dict)}))
    used, rts = set(), []
    for g in ep["eval"]["goals"]:
        gold = g["when"]["at_tick"] * tick; delta = g["when"]["tolerance_ticks"] * tick; sigma = max(120.0, 0.2 * gold)
        errs = []
        for t in g["targets"]:
            c = [(abs(t0 - gold), k) for k, (t0, ds) in enumerate(wf) if t["device_id"] in ds]
            if c: k = min(c)[1]; used.add(k); errs.append(wf[k][0] - gold)
        if not errs: rts.append(0.0); continue
        e = max(errs, key=abs)  # worst target of this goal
        rts.append(math.exp(-max(0.0, abs(e) - delta) / (sigma / EARLY_SHARPNESS if e < 0 else sigma)))
    r_time = sum(rts) / len(rts) if rts else 0.0
    n_extra = len(wf) - len(used)
    dense = max(0.0, 0.1 * m["r_req"] + 0.1 * m["r_valid"] + 0.4 * m["r_goal"] + 0.4 * r_time - EXTRA_PEN * n_extra)
    return {**m, "R_eq1": m["R"], "R": m["S"] + 0.5 * m["St"] + 0.5 * dense, "r_time_v2": r_time, "n_extra": n_extra}


def groups(globs, epdir):
    G = collections.defaultdict(list)
    for pat in globs:
        for f in glob.glob(os.path.join(pat, "*seed_*.json")):
            d = json.load(open(f))
            if d.get("evaluation_result", {}).get("error_type") in ("Simulator Unavailable", "Network Error", "Fast Forward Failure"): continue
            qt = d["query_type"]; ep = json.load(open("%s/%s_feasible_seed_%d.json" % (epdir, qt, d["seed"])))
            G[(qt, d["seed"])].append(reward_v2(d, ep, qt))
    cat = lambda r: "on-time success" if r["St"] else ("loophole success" if r["S"] else "failure")
    print("groups=%d rollouts=%d  " % (len(G), sum(map(len, G.values()))) +
          "  ".join("%s=%d" % (c, sum(cat(r) == c for g in G.values() for r in g)) for c in ("on-time success", "loophole success", "failure")))
    # pass@k headroom (unbiased estimator, Chen et al. 2021): chance that at least one of k samples succeeds
    pk = lambda n, c, k: 1.0 - math.comb(n - c, k) / math.comb(n, k)
    for key in ("S", "St"):
        print("pass@k %-2s " % key + "  ".join("k=%d %.3f" % (k, st.mean(pk(len(g), sum(r[key] for r in g), k) for g in G.values() if len(g) >= k))
                                             for k in (1, 2, 4, 8) if any(len(g) >= k for g in G.values())))
    print("| Reward | informative groups | adv: on-time success | adv: loophole success | adv: failure |\n|---|---|---|---|---|")
    for name, key in (("bin (S)", "S"), ("eq1", "R_eq1"), ("v2", "R")):
        inf, adv = 0, collections.defaultdict(list)
        for g in G.values():
            if len(g) < 2: continue
            rs = [float(r[key]) for r in g]; mu, sd = st.mean(rs), st.pstdev(rs)
            if sd < 1e-3: continue
            inf += 1
            for r, x in zip(g, rs): adv[cat(r)].append(max(-3.0, min(3.0, (x - mu) / (sd + 1e-6))))
        fmt = lambda c: "%+.2f (n=%d)" % (st.mean(adv[c]), len(adv[c])) if adv[c] else "-"
        print("| %s | %d/%d | %s | %s | %s |" % (name, inf, len(G), fmt("on-time success"), fmt("loophole success"), fmt("failure")))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "groups":
        epdir = a[a.index("--epdir") + 1] if "--epdir" in a else "data/train2"
        groups([x for i, x in enumerate(a[1:], 1) if x != "--epdir" and a[i - 1] != "--epdir"], epdir)
