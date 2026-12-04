"""Training dynamics figure: GRPO loss and KL per optimizer step (on-policy outcome-only GRPO vs one small tuning update) and dev success per iteration.

usage (repo root): python3 scripts/analysis/plot_training.py OUT.pdf
reads results/s2A1_train_log.jsonl, results/pscr_train_log.jsonl, results/metrics_{pscr_sft_dev,s2A1dev1..3}.json
"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BETA = 0.02
rows = lambda f: [json.loads(l) for l in open(f)]
A = rows("results/s2A1_train_log.jsonl")
R0 = [r for r in rows("results/pscr_train_log.jsonl") if r["data"] == "pscr_r0_base.jsonl"]
its = ["s2A1i1.jsonl", "s2A1i2.jsonl", "s2A1i3.jsonl"]


def smooth(v, k=9):
    return [sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]


plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.75), constrained_layout=True)

# (a) loss = clipped surrogate + beta * k3 KL, per step, smoothed; iterations concatenated
step, bounds = 0, []
for k, it in enumerate(its):
    x = [r for r in A if r["data"] == it]
    xs = list(range(step + 1, step + len(x) + 1))
    ax[0].plot(xs, [r["pg"] + BETA * r["kl"] for r in x], color="C0", alpha=0.18, lw=0.6)
    ax[0].plot(xs, smooth([r["pg"] + BETA * r["kl"] for r in x]), color="C0", lw=1.1, label="on-policy GRPO (9-step mean)" if k == 0 else None)
    step += len(x); bounds.append(step)
for b in bounds[:-1]:
    for a in ax[:2]: a.axvline(b + 0.5, color="0.6", lw=0.5, ls=":")
ax[0].axhline(0, color="0.4", lw=0.4)
ax[0].set_title("(a) GRPO loss per step"); ax[0].set_xlabel("optimizer step (iterations 1-3)")
ax[0].legend(frameon=False, loc="lower right", fontsize=6)

# (b) KL to the SFT reference (log scale): on-policy GRPO vs the Stage-1 recipe (R0)
step = 0
for k, it in enumerate(its):
    x = [r for r in A if r["data"] == it]
    xs = list(range(step + 1, step + len(x) + 1)); step += len(x)
    ax[1].plot(xs, [max(r["kl"], 1e-5) for r in x], color="C0", lw=0.8, label="on-policy GRPO" if k == 0 else None)
ax[1].plot(range(1, len(R0) + 1), [max(r["kl"], 1e-5) for r in R0], color="C3", lw=1.0, label="one tuning update")
ax[1].set_yscale("log"); ax[1].set_title(r"(b) KL$(\pi_\theta\,\|\,\pi_{\mathrm{SFT}})$ per step"); ax[1].set_xlabel("optimizer step")
ax[1].legend(loc="lower right", fontsize=6, framealpha=0.9, edgecolor="none")

# (c) dev accuracy: S and St out of 80 after each iteration (0 = SFT)
dev = [json.load(open("results/metrics_%s.json" % t))["qt4-1"] for t in ["pscr_sft_dev", "s2A1dev1", "s2A1dev2", "s2A1dev3"]]
n = dev[0]["n_exp"]
xi = range(len(dev))
ax[2].fill_between(xi, [100 * d["S_ci"][0] for d in dev], [100 * d["S_ci"][1] for d in dev], color="C0", alpha=0.12, lw=0)
ax[2].plot(xi, [100 * d["S"] / n for d in dev], marker="o", ms=3, color="C0", label="success $S$ (95% CI)")
ax[2].plot(xi, [100 * d["St"] / n for d in dev], marker="s", ms=3, color="C2", label=r"strict $S_t$")
ax[2].set_xticks(list(xi)); ax[2].set_xticklabels(["SFT", "1", "2", "3"])
ax[2].set_ylim(0, 40); ax[2].set_ylabel("% of 80 dev episodes"); ax[2].set_xlabel("after iteration")
ax[2].set_title("(c) dev success, on-policy GRPO"); ax[2].legend(frameon=False, loc="upper left", fontsize=6)

fig.savefig(sys.argv[1]); print("wrote", sys.argv[1])
for it in its:
    x = sorted(r["kl"] for r in A if r["data"] == it); print(it, "steps", len(x), "median KL %.4f" % x[len(x) // 2])
