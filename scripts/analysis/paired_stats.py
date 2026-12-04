"""Paired comparison of two runs on the same episodes (exact McNemar + bootstrap CI of the rate difference).

usage: paired_stats.py EPISODES_CSV LABEL_A LABEL_B [--metric S|St] [--qt qt4-1,...]
  EPISODES_CSV comes from timing_audit.py (columns label, qt, seed, S, St, ...).
Only episodes present for both labels are compared.
"""
import csv, random, sys
from math import comb


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def compare(rows, la, lb, metric, qt):
    A = {r["seed"]: int(r[metric]) for r in rows if r["label"] == la and r["qt"] == qt}
    B = {r["seed"]: int(r[metric]) for r in rows if r["label"] == lb and r["qt"] == qt}
    seeds = sorted(A.keys() & B.keys())
    if not seeds: return None
    pairs = [(A[s], B[s]) for s in seeds]; n = len(pairs)
    b = sum(x == 1 and y == 0 for x, y in pairs); c = sum(x == 0 and y == 1 for x, y in pairs)
    rng = random.Random(0); diffs = []
    for _ in range(10000):
        smp = [pairs[rng.randrange(n)] for _ in range(n)]
        diffs.append(sum(y - x for x, y in smp) / n)
    diffs.sort()
    return {"qt": qt, "n": n, "A": sum(x for x, _ in pairs), "B": sum(y for _, y in pairs), "A_only": b, "B_only": c,
            "diff": (c - b) / n, "ci": (diffs[249], diffs[9749]), "p": mcnemar_exact(b, c)}


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
    path, la, lb = a[0], a[1], a[2]; metric = opt("--metric", "S")
    rows = list(csv.DictReader(open(path)))
    qts = opt("--qt", ",".join(sorted({r["qt"] for r in rows}))).split(",")
    print("| Split | n | %s %s | %s %s | only A | only B | B-A (95%% CI) | McNemar p |" % (la, metric, lb, metric))
    print("|---|---|---|---|---|---|---|---|")
    for qt in qts:
        r = compare(rows, la, lb, metric, qt)
        if r: print("| %s | %d | %d | %d | %d | %d | %+.3f [%+.3f, %+.3f] | %.3f |" % (
            qt, r["n"], r["A"], r["B"], r["A_only"], r["B_only"], r["diff"], r["ci"][0], r["ci"][1], r["p"]))
