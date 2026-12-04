"""Stage 3 benchmark analysis (QT4-2): per-episode table, then paired tests, timing, the read -> reason -> on-time funnel,
episode overlap and power.

usage (SimuHome venv, repo root): python scripts/analysis/stage3_bench.py [OUT_PREFIX]   (default results/analysis/stage3)
Runs: base, sft (psft4t), armA (ps2A1, Kaggle), b3A / b3C / b3D (Stage 3 arms, Babel) under results/episodes.
Writes <OUT_PREFIX>_episodes.csv and prints every table.
  anchor   : the agent read the goal's anchor appliance (failure_taxonomy.anchor_checked: get_attribute / get_all_attributes /
             get_device_structure on it, get_room_states of its room, or get_home_state)
  reasoned : some thought mentions the appliance's countdown, remaining time or end time (REASON regex below)
  on_time  : every goal has a workflow starting within 60 s of gold, whatever the outcome (St also needs S = 1)
"""
import collections, csv, glob, json, os, random, re, statistics as st, sys
from math import comb
sys.path.insert(0, ".")
from scripts.reward_v2 import reward_v2
from scripts.timing_audit import signed_errors, INFRA
from scripts.analysis.failure_taxonomy import anchor_checked, category

RUNS = {"base": "pbase", "sft": "psft4t", "armA": "ps2A1", "b3A": "pb3A", "b3C": "pb3C", "b3D": "pb3D"}
REASON = re.compile(r"countdown|remaining|count down|finishes in|will finish|ends? at|end time|finish(?:es)? at|operational ?state|cycle", re.I)
out = sys.argv[1] if len(sys.argv) > 1 else "results/analysis/stage3"
rng = random.Random(0)

rows = []
for lab, tag in RUNS.items():
    pick = {}  # same dedupe as metrics.py: prefer a non-infrastructure result, latest first
    for f in sorted(glob.glob("results/episodes/%s_qt4-2_*/*/*seed_*.json" % tag), key=os.path.getmtime):
        d = json.load(open(f))
        if d["seed"] not in pick or d.get("evaluation_result", {}).get("error_type") not in INFRA: pick[d["seed"]] = d
    for seed, d in sorted(pick.items()):
        ep = json.load(open("data/benchmark/qt4-2_feasible_seed_%d.json" % seed)); m = reward_v2(d, ep, "qt4-2")
        errs = signed_errors(d, ep); se = [e for e in errs if e is not None]
        rows.append({"label": lab, "seed": seed, "S": m["S"], "St": m["St"], "R_eq1": round(m["R_eq1"], 4), "R_v2": round(m["R"], 4),
                     "cat": category(d, ep), "anchor": anchor_checked(d, ep) or 0,
                     "reasoned": int(bool(REASON.search(" ".join(str(s.get("thought", "")) for s in d.get("steps") or [])))),
                     "on_time": int(bool(errs) and all(e is not None and abs(e) <= 60 for e in errs)),
                     "steps": len(d.get("steps") or []), "worst_err_min": round(max(se, key=abs) / 60, 2) if se else "",
                     "signed_err_min": ";".join("%.2f" % (e / 60) for e in se)})
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
with open(out + "_episodes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
by = {l: {r["seed"]: r for r in rows if r["label"] == l} for l in RUNS}
seeds = sorted(set.intersection(*(set(v) for v in by.values())))
assert len(seeds) == 50, "expected 50 common QT4-2 episodes, got %d" % len(seeds)
E = lambda r: [float(x) for x in r["signed_err_min"].split(";") if x]


def mcnemar(a, b, key):
    x = sum(by[a][s][key] and not by[b][s][key] for s in seeds); y = sum(by[b][s][key] and not by[a][s][key] for s in seeds); n = x + y
    return x, y, 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)


def signflip(d, n=20000):
    obs = st.mean(d); c = sum(abs(st.mean([v if rng.random() < .5 else -v for v in d])) >= abs(obs) - 1e-12 for _ in range(n))
    return obs, (c + 1) / (n + 1)


print("## Per run (QT4-2, n=50)\n| run | S | St | on time | read | read+reasoned | R eq1 | R v2 | format err | unfinished | steps |\n|---|---|---|---|---|---|---|---|---|---|---|")
for l in RUNS:
    rs = [by[l][s] for s in seeds]; c = collections.Counter(r["cat"] for r in rs)
    print("| %s | %d | %d | %d | %d | %d | %.3f | %.3f | %d | %d | %.1f |" % (l, sum(r["S"] for r in rs), sum(r["St"] for r in rs), sum(r["on_time"] for r in rs),
          sum(r["anchor"] for r in rs), sum(r["anchor"] and r["reasoned"] for r in rs), st.mean(r["R_eq1"] for r in rs), st.mean(r["R_v2"] for r in rs),
          c["format_error"], c["no_finish"], st.mean(r["steps"] for r in rs)))
PAIRS = [("sft", "b3A"), ("sft", "b3C"), ("sft", "b3D"), ("b3A", "b3C"), ("b3A", "b3D"), ("b3C", "b3D"), ("armA", "b3A"), ("base", "sft")]
print("\n## Paired exact McNemar (only-first / only-second / p)")
for key in ("S", "St", "on_time", "anchor"):
    print("  %-8s " % key + "  ".join("%s>%s %d/%d p=%.3g" % (a, b, *mcnemar(a, b, key)) for a, b in PAIRS))
print("\n## Paired sign-flip permutation on per-episode reward (diff = second - first)")
for key in ("R_eq1", "R_v2"):
    print("  %-6s " % key + "  ".join("%s>%s %+.3f p=%.3f" % (a, b, *signflip([by[b][s][key] - by[a][s][key] for s in seeds])) for a, b in PAIRS[:6]))

print("\n## Tolerance sweep: successes whose every goal starts within tau minutes of gold")
taus = [1, 2, 5, 10, 15, 30, 60]
for l in RUNS:
    print("  %-5s " % l + " ".join("<=%gm:%d" % (t, sum(bool(r["S"] and E(r) and all(abs(e) <= t for e in E(r))) for r in by[l].values())) for t in taus))
print("\n## Goal-level timing (all scheduled goals)")
for l in RUNS:
    e = [x for r in by[l].values() for x in E(r)]
    print("  %-5s goals %d  median signed %.1f min  median |err| %.1f  within 1 min %d" % (l, len(e), st.median(e), st.median(abs(x) for x in e), sum(abs(x) <= 1 for x in e)))

print("\n## Funnel: read -> reasoned -> on-time timing outcome (pooled over sft, armA, b3A, b3C, b3D)")
pool = [r for l in ("sft", "armA", "b3A", "b3C", "b3D") for r in by[l].values()]
for name, fn in [("read+reasoned", lambda r: r["anchor"] and r["reasoned"]), ("read only", lambda r: r["anchor"] and not r["reasoned"]), ("no read", lambda r: not r["anchor"])]:
    g = [r for r in pool if fn(r)]; print("  %-14s n=%3d on time %d (%.0f%%)" % (name, len(g), sum(r["on_time"] for r in g), 100 * sum(r["on_time"] for r in g) / len(g)))
for l in RUNS:
    for flag in (1, 0):
        g = [float(r["worst_err_min"]) for r in by[l].values() if r["anchor"] == flag and r["worst_err_min"] != ""]
        if g: print("  %-5s read=%d scheduled %2d median |worst err| %.1f min" % (l, flag, len(g), st.median(abs(x) for x in g)))

print("\n## Overlap of solved episodes")
sol = {l: {s for s in seeds if by[l][s]["S"]} for l in RUNS}
for a, b in [("b3A", "b3C"), ("b3A", "b3D"), ("b3C", "b3D"), ("sft", "b3C")]:
    print("  J(%s,%s) = %.2f" % (a, b, len(sol[a] & sol[b]) / max(1, len(sol[a] | sol[b]))))
cnt = collections.Counter(sum(s in sol[l] for l in ("sft", "armA", "b3A", "b3C", "b3D")) for s in seeds)
print("  solved by all three arms %d, by at least one %d; episodes by number of runs solving them %s" % (
    len(sol["b3A"] & sol["b3C"] & sol["b3D"]), len(sol["b3A"] | sol["b3C"] | sol["b3D"]), dict(sorted(cnt.items()))))
print("\n## Power of exact McNemar (alpha .05) if observed discordance rates were true")
for a, b in [("b3A", "b3C"), ("b3A", "b3D"), ("sft", "b3C")]:
    p10 = len(sol[a] - sol[b]) / 50; p01 = len(sol[b] - sol[a]) / 50; res = []
    for n in (50, 100, 200, 400):
        hit = 0
        for _ in range(1500):
            u = [rng.random() for _ in range(n)]; x = sum(v < p10 for v in u); y = sum(p10 <= v < p10 + p01 for v in u)
            hit += (x + y > 0 and min(1.0, 2 * sum(comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y)) < .05)
        res.append("n=%d %.2f" % (n, hit / 1500))
    print("  %s vs %s: %s" % (a, b, "  ".join(res)))
