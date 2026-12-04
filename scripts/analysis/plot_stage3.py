"""Stage 3 timing figure: signed start error of every scheduled goal on the QT4-2 test set, per model,
with episode counts (read anchor, read + reasoned, on time) at the right.

usage (repo root): python3 scripts/analysis/plot_stage3.py OUT.pdf [LABEL ...]   (optional: plot only these runs, e.g. sft b3A b3C)
reads results/analysis/stage3_episodes.csv (written by scripts/analysis/stage3_bench.py)
"""
import csv, random, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("sft", "SFT"), ("b3A", "outcome-only"), ("b3C", "timing-aware"), ("b3D", "early-gated")]
MODELS = [m for m in MODELS if m[0] in sys.argv[2:]] or MODELS
rows = list(csv.DictReader(open("results/analysis/stage3_episodes.csv")))
rng = random.Random(0)
COLS = (50, 63, 76)  # x positions of the per-model episode counts (right of the plot)
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
fig, ax = plt.subplots(figsize=(6.9, 1.7), constrained_layout=True)
ax.axvspan(-1, 1, color="#2a9d55", alpha=.25, lw=0)
ax.axvline(0, color="#2a9d55", lw=.8)
for y, (lab, name) in enumerate(reversed(MODELS)):
    pts = [(float(e), r["S"] == "1") for r in rows if r["label"] == lab for e in r["signed_err_min"].split(";") if e]
    for ok in (False, True):
        xs = [x for x, s in pts if s == ok]
        ax.scatter(xs, [y + rng.uniform(-.22, .22) for _ in xs], s=9, lw=.6, zorder=3,
                   facecolors="#1f4e79" if ok else "none", edgecolors="#1f4e79" if ok else "#8a8a8a")
    m = st.median(x for x, _ in pts)
    ax.plot([m, m], [y - .34, y + .34], color="#c0392b", lw=1.6, zorder=4)
    ep = [r for r in rows if r["label"] == lab]
    for x, v in zip(COLS, (sum(r["anchor"] == "1" for r in ep), sum(r["anchor"] == "1" and r["reasoned"] == "1" for r in ep), sum(r["on_time"] == "1" for r in ep))):
        ax.text(x, y, str(v), va="center", ha="center", fontsize=7)
ax.set_yticks(range(len(MODELS)), [n for _, n in reversed(MODELS)])
ax.tick_params(axis="y", length=0)
ax.set_xlim(-95, 82); ax.set_xticks(range(-80, 41, 20)); ax.spines["bottom"].set_bounds(-95, 40)
for x, h in zip(COLS, ("read\nanchor", "read +\nreasoned", "on\ntime")):
    ax.text(x, len(MODELS) - .45, h, ha="center", va="bottom", fontsize=6.5, linespacing=.9)
ax.set_xlabel("start time minus target time of each scheduled goal (minutes; negative = early)")
ax.scatter([], [], s=9, color="#1f4e79", label="goal in a successful episode")
ax.scatter([], [], s=9, facecolors="none", edgecolors="#8a8a8a", label="goal in a failed episode")
ax.plot([], [], color="#c0392b", lw=1.6, label="median")
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=6.5, handletextpad=.3)
fig.savefig(sys.argv[1])
