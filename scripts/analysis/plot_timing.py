"""Figures for the strict-timing analysis (needs matplotlib; no SimuHome imports).

usage:
  plot_timing.py hist EPISODES_CSV OUT.pdf [--qt qt4-2] [--labels base,sft]
      signed timing error of every scheduled goal, one histogram per label (from timing_audit.py)
  plot_timing.py example RESULT_JSON EPISODE_JSON OUT.pdf [--event "dishwasher finishes" --event-offset-min 20]
      timeline of one episode: query time, scheduled start(s), gold time with the +-tolerance check window,
      and optionally the triggering event (gold minus offset)
  plot_timing.py failures FAILURES_CSV OUT.pdf [--labels base,sft]
      stacked bars of failure categories per model and split (from failure_taxonomy.py)
"""
import csv, json, sys
from datetime import datetime, timedelta
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = "%Y-%m-%d %H:%M:%S"
a = sys.argv[1:]
opt = lambda k, dflt=None: a[a.index(k) + 1] if k in a else dflt
NAME = {"base": "zero-shot", "sft": "SFT", "armA": "on-policy GRPO", "b3A": "outcome-only", "b3C": "timing-aware", "b3D": "early-gated"}  # run label -> report name
QT = {"qt4-1": "time-based", "qt4-2": "event-based", "qt4-3": "coordinated"}  # split -> report name
KEEP = opt("--labels", "").split(",")  # optional: only these run labels
keep = lambda r: KEEP == [""] or r["label"] in KEEP


def hist(path, out, qt):
    rows = [r for r in csv.DictReader(open(path)) if r["qt"] == qt and keep(r)]
    labels = sorted({r["label"] for r in rows})
    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 2.6), sharey=True, squeeze=False)
    for ax, lab in zip(axes[0], labels):
        rs = [r for r in rows if r["label"] == lab]
        errs = [(r["S"] == "1", float(e)) for r in rs for e in r["signed_err_s"].split(";") if e]
        clip = lambda e: max(-120, min(120, e / 60))
        groups = [[clip(e) for s, e in errs if s and abs(e) <= 60], [clip(e) for s, e in errs if s and abs(e) > 60],
                  [clip(e) for s, e in errs if not s]]
        ax.hist(groups, bins=list(range(-120, 125, 5)), stacked=True, color=["#1b9e77", "#d95f02", "#bbbbbb"],
                label=["success, on time (St)", "success, >60 s off (loophole)", "failure"])
        ax.set_title(NAME.get(lab, lab), fontsize=9); ax.set_xlabel("scheduled - gold (min, clipped at ±120)", fontsize=8)
    axes[0][0].set_ylabel("goals", fontsize=8); axes[0][-1].legend(fontsize=7)
    fig.suptitle("Timing error, %s episodes" % QT.get(qt, qt), fontsize=10); fig.tight_layout(); fig.savefig(out)


def example(res_path, ep_path, out):
    d, ep = json.load(open(res_path)), json.load(open(ep_path))
    hc = ep["initial_home_config"]; tick = float(hc.get("tick_interval", 0.1)); base = datetime.strptime(hc["base_time"], F)
    g = ep["eval"]["goals"][0]; gold = base + timedelta(seconds=g["when"]["at_tick"] * tick)
    tol = timedelta(seconds=g["when"]["tolerance_ticks"] * tick)
    sched = sorted({datetime.strptime(i["params"]["start_time"], F) for i in d["tools_invoked"] if i["tool"] == "schedule_workflow"})
    mins = lambda t: (t - base).total_seconds() / 60
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    ax.axhline(0, color="#444", lw=1)
    ax.axvspan(mins(gold - tol), mins(gold + tol), color="#1b9e77", alpha=0.35)
    marks = [(0, "query issued\n%s" % base.strftime("%H:%M"), "#444"), (mins(gold), "gold time\n%s" % gold.strftime("%H:%M"), "#1b9e77")]
    marks += [(mins(t), "agent scheduled\n%s" % t.strftime("%H:%M"), "#d95f02") for t in sched]
    if opt("--event"):
        ev = gold - timedelta(minutes=float(opt("--event-offset-min", 0)))
        marks.append((mins(ev), "%s\n%s" % (opt("--event"), ev.strftime("%H:%M")), "#7570b3"))
    for i, (x, txt, col) in enumerate(sorted(marks)):
        ax.plot([x], [0], "o", color=col, ms=7); ax.annotate(txt, (x, 0), xytext=(0, 12 if i % 2 == 0 else -30),
                                                           textcoords="offset points", ha="center", fontsize=7, color=col)
    ax.set_yticks([]); ax.set_ylim(-1, 1); ax.set_xlabel("minutes after the query", fontsize=8)
    ax.set_title("Evaluator checks device state only in the shaded ±%ds window: a persistent state set early still passes"
                 % tol.total_seconds(), fontsize=8)
    for s in ("left", "right", "top"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out)


def failures(path, out):
    """stacked bars of failure_taxonomy.py categories, one bar per (label, split)"""
    rows = [r for r in csv.DictReader(open(path)) if keep(r)]
    cats = ["success", "format_error", "no_finish", "gave_up", "no_schedule", "missed_device", "early", "late", "right_time_wrong_action"]
    cols = ["#1b9e77", "#666666", "#999999", "#cccccc", "#e6ab02", "#7570b3", "#d95f02", "#e7298a", "#66a61e"]
    keys = sorted({(r["qt"], r["label"]) for r in rows})
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(keys), 3.0)); bottom = [0] * len(keys)
    for c, col in zip(cats, cols):
        v = [sum(r["category"] == c for r in rows if (r["qt"], r["label"]) == k) for k in keys]
        ax.bar(range(len(keys)), v, bottom=bottom, color=col, label=c.replace("_", " ")); bottom = [b + x for b, x in zip(bottom, v)]
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(["%s\n%s" % (NAME.get(l, l), QT.get(q, q)) for q, l in keys], fontsize=7)
    ax.set_ylabel("episodes", fontsize=8); ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(out)


if a[0] == "hist": hist(a[1], a[2], opt("--qt", "qt4-2"))
elif a[0] == "failures": failures(a[1], a[2])
elif a[0] == "example": example(a[1], a[2], a[3])
