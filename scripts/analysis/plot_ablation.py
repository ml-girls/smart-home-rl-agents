"""Reward-ablation figure. (a) mean GRPO advantage each reward gives each behaviour on the shared QT4-2 training pool;
(b) QT4-2 test outcomes of SFT and the models trained with each reward (partial credit was scored, not trained).

usage (repo root): python3 scripts/analysis/plot_ablation.py OUT.pdf
reads results/analysis/stage3_mechanism.csv and results/analysis/stage3_episodes.csv (scripts/analysis/stage3_mechanism.py, stage3_bench.py)
"""
import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REWARDS = [("bin", "outcome-only", "#257de0"), ("eq1", "partial credit", "#f47230"), ("v2", "timing-aware", "#00b894"), ("v2g", "early-gated", "#f2a600")]
MODELS = [("sft", "SFT", "#9a9a9a"), ("b3A", "outcome-only", "#257de0"), ("b3C", "timing-aware", "#00b894"), ("b3D", "early-gated", "#f2a600")]
pool = list(csv.DictReader(open("results/analysis/stage3_mechanism.csv")))
eps = list(csv.DictReader(open("results/analysis/stage3_episodes.csv")))
BEHAV = [("loophole\npass", lambda r: r["S"] == "1" and r["St"] == "0"), ("on-time\nsuccess", lambda r: r["St"] == "1"),
         ("read\nanchor", lambda r: r["anchor"] == "1"), ("all goals\nwithin 5 min", lambda r: r["within5"] == "1")]
TEST = [("success $S$", lambda r: r["S"] == "1"), ("strict $S_t$", lambda r: r["St"] == "1"), ("on time", lambda r: r["on_time"] == "1"),
        ("read anchor", lambda r: r["anchor"] == "1"), ("broken", lambda r: r["cat"] in ("format_error", "no_finish"))]

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.9, 1.9), constrained_layout=True)


def bars(a, groups, series, value, fmt=None):
    w = 0.8 / len(series)
    for k, (key, name, col) in enumerate(series):
        xs = [i + (k - (len(series) - 1) / 2) * w for i in range(len(groups))]
        vs = [value(key, f) for _, f in groups]
        a.bar(xs, vs, w * 0.92, color=col, label=name)
        for x, v in zip(xs, vs) if fmt else ():
            a.text(x, v + 0.6, fmt.format(v), ha="center", fontsize=5.5, color="#333")
    a.set_xticks(range(len(groups)), [g for g, _ in groups]); a.tick_params(axis="x", length=0)
    a.legend(frameon=False, fontsize=6, loc="upper left", ncol=len(series), handlelength=1, columnspacing=0.8)


def adv(key, f):
    v = [float(r["adv_" + key]) for r in pool if f(r)]
    return sum(v) / len(v)


bars(ax[0], BEHAV, REWARDS, adv)
ax[0].yaxis.grid(True, color="#e6e6e6", lw=0.5); ax[0].set_axisbelow(True)
ax[0].axhline(0, color="#666", lw=0.5); ax[0].set_ylim(-0.4, 3.2)
ax[0].set_ylabel("mean GRPO advantage"); ax[0].set_title("(a) what each reward reinforces (training pool)")
bars(ax[1], TEST, MODELS, lambda key, f: sum(f(r) for r in eps if r["label"] == key), "{:d}")
ax[1].set_ylim(0, 42); ax[1].set_ylabel("episodes (of 50)"); ax[1].set_title("(b) event-based test set, trained models")
fig.savefig(sys.argv[1]); print("wrote", sys.argv[1])
