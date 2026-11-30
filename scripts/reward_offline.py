"""Offline comparison of the three rewards (bin / eq1 / v2) on existing benchmark episodes (no new rollouts).

usage:
  reward_offline.py score [--epdir data/benchmark] [--out results/analysis/reward_offline] LABEL=RUN_GLOB [...]
      (SimuHome venv) scores every episode under each reward, writes <out>_episodes.csv, prints per-split tables:
      mean reward, mean reward by outcome (on-time success / loophole success / failure), Spearman with St,
      and signal density = share of bootstrap groups of G=8 episodes (same split, same model) whose reward
      variance is nonzero (the GRPO "informative group" test, sd >= 1e-3 as in build_rl_recipe.py).
  reward_offline.py plot EPISODES_CSV OUT.pdf [--label sft]      (system python3 with matplotlib; also writes OUT.png)

eq1 = metrics.episode_metrics R with the training default (RTIME off: no time term on QT4-2/3); v2 = reward_v2.R.
Greedy benchmark episodes have one rollout per prompt, so bootstrap groups mix prompts: they mimic the reward
distribution of a group, not on-policy within-prompt variance.
"""
import csv, glob, os, random, statistics as st, sys

a = sys.argv[1:]
opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
REWARDS = (("bin", 1.0), ("eq1", 1.5), ("v2", 2.0))  # name, max reward (for the normalised figure)
CATS = ("on-time success", "loophole success", "failure")
G, B, INF = 8, 10000, 1e-3


def density(rs, rng):
    return sum(st.pstdev(rng.choices(rs, k=G)) >= INF for _ in range(B)) / B


def score(pairs, epdir, out):
    import json
    sys.path.insert(0, ".")
    from scripts.reward_v2 import reward_v2
    from scripts.timing_audit import INFRA
    rows = []
    for lab, pat in pairs:
        pick = {}  # same dedupe as timing_audit/metrics: prefer a non-infrastructure result, latest first
        for f in sorted(glob.glob(os.path.join(pat, "*seed_*.json")), key=os.path.getmtime):
            d = json.load(open(f)); k = (d["query_type"], d["seed"])
            if k not in pick or d.get("evaluation_result", {}).get("error_type") not in INFRA: pick[k] = d
        for (qt, seed), d in sorted(pick.items()):
            m = reward_v2(d, json.load(open("%s/%s_feasible_seed_%d.json" % (epdir, qt, seed))), qt)
            rows.append({"label": lab, "qt": qt, "seed": seed, "S": m["S"], "St": m["St"],
                         "cat": CATS[0] if m["St"] else CATS[1] if m["S"] else CATS[2],
                         "bin": m["S"], "eq1": round(m["R_eq1"], 4), "v2": round(m["R"], 4)})
    with open(out + "_episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rng = random.Random(0)
    for lab in dict(pairs):
        print("\n## %s" % lab)
        print("| Split | n | reward | mean | on-time success | loophole success | failure | Spearman vs St | AUC(St) | informative groups (G=8) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for qt in sorted({r["qt"] for r in rows if r["label"] == lab}) + ["all"]:
            rs = [r for r in rows if r["label"] == lab and qt in (r["qt"], "all")]
            for k, _ in REWARDS:
                x = [float(r[k]) for r in rs]; sts = [r["St"] for r in rs]
                by = lambda c: ("%.3f (%d)" % (st.mean(float(r[k]) for r in rs if r["cat"] == c), sum(r["cat"] == c for r in rs))
                                if any(r["cat"] == c for r in rs) else "-")
                pos, neg = [v for v, t in zip(x, sts) if t], [v for v, t in zip(x, sts) if not t]
                ok = pos and neg and len(set(x)) > 1  # AUC = P(on-time success outranks any St=0 episode), ties count 1/2
                rho = "%.2f" % st.correlation(x, sts, method="ranked") if ok else "n/a"
                auc = "%.3f" % (sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / len(pos) / len(neg)) if ok else "n/a"
                print("| %s | %d | %s | %.3f | %s | %s | %s | %s | %s | %.1f%% |" % (qt, len(rs), k, st.mean(x), by(CATS[0]), by(CATS[1]),
                                                                                by(CATS[2]), rho, auc, 100 * density(x, rng)))


def plot(path, out, label):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in csv.DictReader(open(path)) if r["label"] == label]
    qts = sorted({r["qt"] for r in rows})
    col = {"bin": "#999999", "eq1": "#E69F00", "v2": "#0072B2"}  # Okabe-Ito
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.0), gridspec_kw={"width_ratios": [1.15, 1]})
    w, rng = 0.26, random.Random(0)
    for j, (k, mx) in enumerate(REWARDS):
        ys = [st.mean(float(r[k]) / mx for r in rows if r["cat"] == c) for c in CATS]
        ax1.bar([i + (j - 1) * w for i in range(3)], ys, w, color=col[k], label=k)
        ys = [100 * density([float(r[k]) for r in rows if r["qt"] == q], rng) for q in qts]
        ax2.bar_label(ax2.bar([i + (j - 1) * w for i in range(len(qts))], ys, w, color=col[k], label=k), fmt="%.0f", fontsize=6, padding=1)
    n = [sum(r["cat"] == c for r in rows) for c in CATS]
    ax1.set_xticks(range(3)); ax1.set_xticklabels(["on-time\nsuccess (%d)" % n[0], "loophole\nsuccess (%d)" % n[1], "failure (%d)" % n[2]])
    ax1.set_ylabel("mean reward / max"); ax1.set_ylim(0, 1.05); ax1.set_title("(a) reward by outcome", fontsize=8)
    ax1.legend(frameon=False, fontsize=7, loc="upper right")
    ax2.set_xticks(range(len(qts))); ax2.set_xticklabels([q.upper() for q in qts])
    ax2.set_ylabel("groups with reward variance (%)"); ax2.set_ylim(0, 105); ax2.set_title("(b) signal density, G=8", fontsize=8)
    fig.tight_layout(); fig.savefig(out); fig.savefig(out.rsplit(".", 1)[0] + ".png", dpi=200)


if __name__ == "__main__":
    if a and a[0] == "plot":
        plot(a[1], a[2], opt("--label", "sft"))
    else:
        score([x.split("=", 1) for x in a if "=" in x and not x.startswith("--")],
              opt("--epdir", "data/benchmark"), opt("--out", "results/analysis/reward_offline"))
