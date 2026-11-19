"""Generate report/*.pdf figures, report/tables.tex, report/numbers.tex, report/sample_io.tex from experiment outputs.
Missing results are emitted as \\tbd so nothing is ever guessed. usage: make_report_assets.py <rl_tag> (default rl4b)"""
import collections, glob, json, os, re, sys, textwrap
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.metrics import episode_metrics, wilson

RL = sys.argv[1] if len(sys.argv) > 1 else "rl4b"
MODELS = [("qwen", "Qwen3-4B, ReAct", "base_q4b", "qwen3-4b"),
          ("sft", "Qwen3-4B, SFT", "sft4b", "sft4b"), ("rl", "Qwen3-4B, SFT + GRPO", RL + "final", RL + "final")]
QS = [("qt4-1", "Qone"), ("qt4-2", "Qtwo"), ("qt4-3", "Qthree")]
os.makedirs("report", exist_ok=True)

def load(tag):
    p = "results/metrics_%s.json" % tag
    return json.load(open(p)) if os.path.exists(p) else None

res = {k: load(tag) for k, _, tag, _ in MODELS}
# ---------- numbers.tex + tables.tex
def fmt(v, kind):
    return "\\tbd" if v is None else (("%.3f" % v).lstrip("0") if kind == "R" else "%d" % v)
with open("report/numbers.tex", "w") as nf:
    for k, _, _, _ in MODELS:
        for q, qn in QS:
            r = (res[k] or {}).get(q)
            for m, kind in (("S", "S"), ("St", "St"), ("Rbar", "R")):
                nf.write("\\newcommand{\\%s%s%s}{%s}\n" % (k, qn, {"S": "S", "St": "St", "Rbar": "R"}[m], fmt(r[m] if r else None, kind)))
best = {}
for q, _ in QS:
    for m in ("S", "St", "Rbar"):
        vals = [((res[k] or {}).get(q) or {}).get(m) for k, _, _, _ in MODELS]; vals = [v for v in vals if v is not None]
        best[(q, m)] = max(vals) if vals else None
lines = []
for k, label, _, _ in MODELS:
    cells = []
    for q, _ in QS:
        r = (res[k] or {}).get(q)
        for m, kind in (("S", "S"), ("St", "St"), ("Rbar", "R")):
            c = fmt(r[m] if r else None, kind)
            if r and best[(q, m)] is not None and r[m] == best[(q, m)] and r[m] > 0: c = "\\textbf{%s}" % c
            cells.append(c)
    lines.append("    %s & %s \\\\" % (label, " & ".join(cells)))
open("report/tables.tex", "w").write("\n".join(lines) + "\n")

# ---------- figure: main bars
fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
w = 0.2
for i, (k, label, _, _) in enumerate(MODELS):
    S = [((res[k] or {}).get(q) or {}).get("S") for q, _ in QS]; R = [((res[k] or {}).get(q) or {}).get("Rbar") for q, _ in QS]
    ci = [((res[k] or {}).get(q) or {}).get("S_ci") for q, _ in QS]
    ax[0].bar([x + i * w for x in range(3)], [s if s is not None else 0 for s in S], w, label=label.replace("Qwen3-4B, ", "Q4B ").replace("Llama-3.2-3B, ", "L3B "),
              yerr=[[ (s - c[0] * 50) if (s is not None and c) else 0 for s, c in zip(S, ci)], [ (c[1] * 50 - s) if (s is not None and c) else 0 for s, c in zip(S, ci)]], capsize=2)
    ax[1].bar([x + i * w for x in range(3)], [r if r is not None else 0 for r in R], w)
for a, t in zip(ax, ("Successes (of 50)", r"Mean reward $\bar R$ (Eq. 1)")):
    a.set_xticks([x + 1.5 * w for x in range(3)]); a.set_xticklabels(["QT4-1\n(train)", "QT4-2", "QT4-3"]); a.set_title(t, fontsize=9)
ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig("report/fig_main.pdf"); plt.close()

# ---------- figure: SFT loss (parsed from the training log)
def parse_nll(path):
    pts = []
    if os.path.exists(path):
        for m in re.finditer(r"step(\d+)/(\d+) nll=([0-9.]+)", open(path, errors="ignore").read()): pts.append((int(m.group(1)), float(m.group(3))))
    return pts
pts = parse_nll(os.path.expanduser("~/logs/sft4b_train.log"))
if pts:
    plt.figure(figsize=(3.4, 2.4)); plt.plot(*zip(*pts), marker="o", ms=3); plt.xlabel("optimizer step"); plt.ylabel("train NLL"); plt.yscale("log"); plt.tight_layout(); plt.savefig("report/fig_sft_loss.pdf"); plt.close()

# ---------- figure: RL curves (train rollouts + dev) per iteration
stats = [json.loads(l) for l in open("results/rl_stats.jsonl")] if os.path.exists("results/rl_stats.jsonl") else []
stats = [s for s in stats if os.path.basename(s["data"]).startswith(RL + "_i")]
dev = {}
for it in range(1, 20):
    p = "results/metrics_%si%ddev.json" % (RL, it)
    if os.path.exists(p): dev[it] = json.load(open(p)).get("qt4-1")
if stats:
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.3))
    ax[0].plot([i + 1 for i in range(len(stats))], [s["mean_R"] for s in stats], marker="o"); ax[0].set_title(r"train rollouts: mean $R$", fontsize=8)
    ax[1].plot([i + 1 for i in range(len(stats))], [s["success"] for s in stats], marker="o", color="C1"); ax[1].set_title("train rollouts: success rate", fontsize=8)
    if dev: ax[2].plot(list(dev), [d["S"] / max(d["n_done"], 1) for d in dev.values()], marker="o", color="C2"); ax[2].set_title("dev (greedy): success rate", fontsize=8)
    for a in ax: a.set_xlabel("GRPO iteration", fontsize=8)
    plt.tight_layout(); plt.savefig("report/fig_rl.pdf"); plt.close()
logs = [json.loads(l) for l in open("results/grpo_train_log.jsonl")] if os.path.exists("results/grpo_train_log.jsonl") else []
if logs:
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.1))
    for a, k, t in zip(ax, ("kl", "clip", "ratio"), ("KL to SFT reference (k3)", "clip fraction", "mean ratio")): a.plot(range(len(logs)), [l[k] for l in logs]); a.set_title(t, fontsize=8); a.set_xlabel("optimizer step (all iterations)", fontsize=7)
    plt.tight_layout(); plt.savefig("report/fig_rl_diag.pdf"); plt.close()

# ---------- figure: per-device-type goal success on QT4-1 benchmark
def devtype_rates(tag, model):
    ok = collections.Counter(); tot = collections.Counter(); seen = {}
    for f in sorted(glob.glob("experiments/%s_qt4-1_*/%s/*seed_*.json" % (tag, model)), key=os.path.getmtime):
        d = json.load(open(f)); seed = int(f.split("seed_")[1].split(".")[0]); seen[seed] = d
    for seed, d in seen.items():
        ep = json.load(open("data/benchmark/qt4-1_feasible_seed_%d.json" % seed)); ge = {g["goal_index"]: g["satisfied"] for g in d["evaluation_result"].get("goals_eval", [])}
        for i, g in enumerate(ep["eval"]["goals"]):
            for t in g["targets"]: tot[t["device_type"]] += 1; ok[t["device_type"]] += bool(ge.get(i))
    return {k: ok[k] / tot[k] for k in tot}
rates = {k: devtype_rates(tag, m) for k, _, tag, m in MODELS if k in ("qwen", "sft", "rl")}
if any(rates.values()):
    types = sorted({t for r in rates.values() for t in r}); fig, ax = plt.subplots(figsize=(8, 2.4))
    for i, (k, r) in enumerate(rates.items()): ax.bar([x + i * 0.27 for x in range(len(types))], [r.get(t, 0) for t in types], 0.27, label={"qwen": "Qwen3-4B ReAct", "sft": "SFT", "rl": "SFT+GRPO"}[k])
    ax.set_xticks([x + 0.27 for x in range(len(types))]); ax.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=6); ax.set_ylabel("goal success", fontsize=8); ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig("report/fig_devtype.pdf"); plt.close()

# ---------- sample input/output figure (one benchmark QT4-1 episode, models side by side)
def run_of(tag, model, seed):
    best = None
    for f in sorted(glob.glob("experiments/%s_qt4-1_*/%s/qt4-1_feasible_seed_%d.json" % (tag, model, seed)), key=os.path.getmtime): best = f
    return json.load(open(best)) if best else None
def brief(s):
    a = s.get("action_input") or {}
    if s["action"] == "schedule_workflow":
        st = a.get("start_time", "?")[-8:]; steps = "; ".join("%s.%s" % ((x.get("args") or {}).get("device_id", "?").split("_")[-3:-1] and "_".join((x.get("args") or {}).get("device_id", "?").split("_")[-3:]), (x.get("args") or {}).get("command_id") or (x.get("args") or {}).get("attribute_id")) for x in a.get("steps", []))
        return "schedule_workflow @%s: %s" % (st, steps)
    return "%s %s" % (s["action"], json.dumps(a)[:50] if a else "")
cands = []
for seed in range(1, 51):
    runs = {k: run_of(tag, m, seed) for k, _, tag, m in MODELS}
    if all(runs[k] for k in ("qwen", "sft")) and runs["sft"]["evaluation_result"].get("score") == 1 and runs["qwen"]["evaluation_result"].get("score") != 1:
        cands.append((seed, runs))
if cands:
    seed, runs = cands[0]; ep = json.load(open("data/benchmark/qt4-1_feasible_seed_%d.json" % seed))
    out = ["\\begin{figure}[t]", "\\centering\\scriptsize", "\\textbf{Query} (QT4-1 seed %d, now = %s): %s\\\\[3pt]" % (seed, ep["initial_home_config"]["base_time"], ep["query"].replace("%", "\\%").replace("&", "\\&"))]
    for k, label, _, _ in MODELS:
        r = runs.get(k)
        if not r: continue
        steps = [brief(s) for s in r["steps"]][:9]; sc = r["evaluation_result"].get("score")
        body = "\n".join(textwrap.fill(s, 78, subsequent_indent="    ") for s in steps)
        out += ["\\begin{minipage}[t]{0.98\\linewidth}\\textbf{%s} --- score %s, goals %s/%s\\begin{verbatim}" % (label, sc, r["evaluation_result"].get("satisfied_goals", "-"), r["evaluation_result"].get("total_goals", "-")), body, "\\end{verbatim}\\end{minipage}"]
    out += ["\\caption{Sample input and agent trajectories on one held-out QT4-1 episode.}", "\\label{fig:sample}", "\\end{figure}"]
    open("report/sample_io.tex", "w").write("\n".join(out) + "\n")
print("assets written:", sorted(os.listdir("report")))
