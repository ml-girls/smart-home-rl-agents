"""Strict-success tolerance sweep: St recomputed at several timing tolerances from timing_audit episode CSVs.

usage: python3 scripts/analysis/tolerance_sweep.py [results/analysis/bench_timing_episodes.csv ...]
St_tau = official success (S=1) and every goal has a scheduled workflow whose start is within tau of gold
(same closest-workflow rule as metrics.St; tau=60 s must reproduce the St column, asserted below).
"""
import csv, sys

TAUS = [30, 60, 120, 300, 900, 3600, float("inf")]
rows = [r for f in (sys.argv[1:] or ["results/analysis/bench_timing_episodes.csv"]) for r in csv.DictReader(open(f))]


def st(r, tau):
    errs = r["signed_err_s"].split(";")
    return int(r["S"] == "1" and all(e and abs(float(e)) <= tau for e in errs))


assert all(st(r, 60) == int(r["St"]) for r in rows), "tau=60 s does not reproduce St"
print("| Model | Split | n | S | " + " | ".join("St@%s" % ("inf" if t == float("inf") else "%ds" % t if t < 60 else "%dm" % (t // 60)) for t in TAUS) + " |")
print("|---" * (4 + len(TAUS)) + "|")
for lab, qt in sorted({(r["label"], r["qt"]) for r in rows}):
    rs = [r for r in rows if (r["label"], r["qt"]) == (lab, qt)]
    print("| %s | %s | %d | %d | " % (lab, qt, len(rs), sum(r["S"] == "1" for r in rs)) + " | ".join(str(sum(st(r, t) for r in rs)) for t in TAUS) + " |")
