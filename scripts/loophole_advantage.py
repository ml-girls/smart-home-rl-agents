"""GRPO advantage a QT4-2 loophole success (S=1, St=0: scheduled too early, passes the evaluator) would receive under each reward.
usage (SimuHome venv, repo root): loophole_advantage.py RUN_GLOB [...]   e.g. "results/episodes/psft4t_qt4-2_*/*" "results/episodes/ps2A1_qt4-2_*/armA1"
Pools the greedy QT4-2 benchmark episodes of the given runs, draws 20000 bootstrap groups of G=8, keeps groups with reward
sd >= 1e-3 (the informative-group test in build_rl_recipe.py), and averages the clipped z-score advantage of loophole members.
Rewards: bin = S; eq1 = metrics Eq. 1; v2 = reward_v2; v2-no-outcome = v2 minus the S term; v2g = early-gated v2 (REWARD=v2g in build_rl_recipe.py:
any goal scheduled > 60 s early -> 0, else 1.5 St + 0.5 dense_v2)."""
import glob, json, os, random, statistics as st, sys
sys.path.insert(0, ".")
from scripts.reward_v2 import reward_v2
from scripts.timing_audit import INFRA, signed_errors

rows = []
for pat in sys.argv[1:]:
    pick = {}  # same dedupe as metrics.py: prefer a non-infrastructure result, latest first
    for f in sorted(glob.glob(pat + "/*seed_*.json"), key=os.path.getmtime):
        d = json.load(open(f))
        if d["seed"] not in pick or d.get("evaluation_result", {}).get("error_type") not in INFRA: pick[d["seed"]] = d
    for seed, d in pick.items():
        ep = json.load(open("data/benchmark/qt4-2_feasible_seed_%d.json" % seed)); m = reward_v2(d, ep, "qt4-2")
        dense = m["R"] - m["S"] - 0.5 * m["St"]  # 0.5 * dense_v2
        early = any(e is not None and e < -60 for e in signed_errors(d, ep))
        rows.append({"loop": bool(m["S"] and not m["St"]), "bin": m["S"], "eq1": m["R_eq1"], "v2": m["R"],
                     "v2-no-outcome": 0.5 * m["St"] + dense, "v2g": 0.0 if early else 1.5 * m["St"] + dense})
print("%d episodes, %d loophole successes, %d on-time successes" % (len(rows), sum(r["loop"] for r in rows), sum(r["v2"] >= 1.5 for r in rows)))
print("| reward | mean advantage of a loophole success | loophole samples in informative groups |\n|---|---|---|")
rng = random.Random(0)
for k in ("bin", "eq1", "v2", "v2-no-outcome", "v2g"):
    a = []
    for _ in range(20000):
        g = rng.choices(rows, k=8); rs = [r[k] for r in g]; mu, sd = st.mean(rs), st.pstdev(rs)
        if sd >= 1e-3: a += [max(-3.0, min(3.0, (r[k] - mu) / (sd + 1e-6))) for r in g if r["loop"]]
    print("| %s | %+.2f | %d |" % (k, st.mean(a), len(a)))
