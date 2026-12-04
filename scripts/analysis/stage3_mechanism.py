"""Stage 3 mechanism analysis: which behaviours does each reward's GRPO advantage reinforce on the shared rollout pool?

usage (SimuHome venv, repo root): python scripts/analysis/stage3_mechanism.py [POOL_GLOB] [EPDIR] [OUT_CSV]
  defaults: Babel's Stage 3 pool "results/episodes/b3poolq2_j*/sft" (the rollouts arms A / C / D trained on), data/train_q2,
  results/analysis/stage3_mechanism.csv. The Kaggle pool (same SFT, episodes and temperature) is "results/episodes/s3poolq2_j*/sft".
For each trajectory of the pool: behaviour features (S, St, early, anchor read, format error, timing error) and the
clipped group z-score advantage under bin / eq1 / v2 / v2g, computed exactly as build_rl_recipe.py does (group = 8 rollouts of
one training episode, sd >= 1e-3 informative, else advantage 0). Prints informative-group counts (must reproduce the
recipe stats) and, per reward, the mean advantage of trajectories with / without each behaviour.
"""
import collections, csv, glob, json, os, statistics as st, sys
sys.path.insert(0, ".")
from scripts.reward_v2 import reward_v2
from scripts.timing_audit import signed_errors, INFRA
from scripts.analysis.failure_taxonomy import anchor_checked, category
import re
REASON = re.compile(r"countdown|remaining|count down|finishes in|will finish|ends? at|end time|finish(?:es)? at|operational ?state|cycle", re.I)  # as in stage3_bench.py

a = sys.argv[1:] + [None] * 3
pool = a[0] or "results/episodes/b3poolq2_j*/sft"; epdir = a[1] or "data/train_q2"; out = a[2] or "results/analysis/stage3_mechanism.csv"
G = collections.defaultdict(list)
for f in glob.glob(os.path.join(pool, "*seed_*.json")):
    d = json.load(open(f))
    if d.get("evaluation_result", {}).get("error_type") in INFRA: continue
    ep = json.load(open("%s/qt4-2_feasible_seed_%d.json" % (epdir, d["seed"])))
    m = reward_v2(d, ep, "qt4-2"); errs = [e for e in signed_errors(d, ep) if e is not None]
    early = any(e < -60 for e in errs)
    G[d["seed"]].append({
        "seed": d["seed"], "run": f.split("/")[-3], "S": m["S"], "St": m["St"], "early": int(early),
        "anchor": anchor_checked(d, ep) or 0, "reasoned": int(bool(REASON.search(" ".join(str(x.get("thought", "")) for x in d.get("steps") or [])))), "cat": category(d, ep),
        "fmt": int(category(d, ep) == "format_error"), "sched": int(bool(errs)),
        "abs_err_min": round(st.mean(abs(e) for e in errs) / 60, 2) if errs else "",
        "within5": int(bool(errs) and all(abs(e) <= 300 for e in errs)),
        "bin": float(m["S"]), "eq1": m["R_eq1"], "v2": m["R"], "v2g": 0.0 if early else 1.5 * m["St"] + (m["R"] - m["S"] - 0.5 * m["St"])})

K = ("bin", "eq1", "v2", "v2g")  # eq1 = partial credit (arm B, never trained); no timing term on QT4-2
rows = []
for seed, g in G.items():
    for k in K:
        rs = [x[k] for x in g]; mu, sd = st.mean(rs), st.pstdev(rs)
        for x in g: x["adv_" + k] = 0.0 if sd < 1e-3 else max(-3.0, min(3.0, (x[k] - mu) / (sd + 1e-6)))
        for x in g: x["inf_" + k] = int(sd >= 1e-3)
    rows += g
print("pool: %d trajectories in %d groups; S=%d St=%d early=%d anchor=%d" % (len(rows), len(G), sum(r["S"] for r in rows),
      sum(r["St"] for r in rows), sum(r["early"] for r in rows), sum(r["anchor"] for r in rows)))
for k in K:
    print("%-4s informative groups %d/%d, mean reward %.3f" % (k, len({r["seed"] for r in rows if r["inf_" + k]}), len(G), st.mean(r[k] for r in rows)))
feats = [("loophole success (S=1,St=0)", lambda r: r["S"] and not r["St"]), ("on-time success (St=1)", lambda r: r["St"]),
         ("early schedule (any goal >60 s early)", lambda r: r["early"]), ("read anchor appliance", lambda r: r["anchor"]), ("read and reasoned about its end", lambda r: r["anchor"] and r["reasoned"]), ("never read it", lambda r: not r["anchor"]),
         ("all goals within 5 min", lambda r: r["within5"]), ("format error", lambda r: r["fmt"]),
         ("scheduled, nothing early, failed", lambda r: r["sched"] and not r["S"] and not r["early"])]
print("\n| behaviour | n | " + " | ".join("adv " + k for k in K) + " |\n|---|---|" + "---|" * len(K))
for name, fn in feats:
    sel = [r for r in rows if fn(r)]
    if sel: print("| %s | %d | %s |" % (name, len(sel), " | ".join("%+.2f" % st.mean(r["adv_" + k] for r in sel) for k in K)))
# net push on anchor reading: mean advantage difference (anchor - no anchor), with episode-level sign
print("\nanchor read: mean adv(anchor) - mean adv(no anchor), and total advantage mass on anchor-reading trajectories")
for k in K:
    a = [r["adv_" + k] for r in rows if r["anchor"]]; b = [r["adv_" + k] for r in rows if not r["anchor"]]
    print("  %-4s diff %+.2f   sum over anchor trajs %+.1f" % (k, st.mean(a) - st.mean(b), sum(a)))
print("advantage correlation with bin over all trajectories: " + "  ".join("%s %.2f" % (k, st.correlation([r["adv_bin"] for r in rows], [r["adv_" + k] for r in rows])) for k in K[1:]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
