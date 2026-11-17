"""Strict-timing audit: per-goal signed timing error and evaluator "loophole passes".

usage: timing_audit.py [--epdir data/benchmark] [--out results/timing_audit] LABEL=RUN_DIR [LABEL=RUN_DIR ...]
  RUN_DIR holds per-episode result JSONs (*seed_*.json) and may be a glob, e.g. "experiments/psft4t_qt4-*/sft".
writes <out>_episodes.csv (one row per episode) and <out>_summary.md (per label x split), prints the summary.

Signed error = (scheduled start of the closest workflow touching the goal's devices) - (gold time), in seconds;
negative = early. Same matching rule as metrics.episode_metrics, which gives S / St / R.
Loophole pass = S=1 but St=0 (official success although some goal's scheduled start is > 60 s off gold).
"""
import csv, glob, json, os, statistics, sys
from datetime import datetime
sys.path.insert(0, ".")
from scripts.metrics import episode_metrics

F = "%Y-%m-%d %H:%M:%S"


def signed_errors(d, ep):
    tick = float(ep["initial_home_config"].get("tick_interval", 0.1))
    base = datetime.strptime(ep["initial_home_config"]["base_time"], F)
    wf = []
    for i in d.get("tools_invoked", []):
        if i["tool"] != "schedule_workflow": continue
        p = i.get("params") or {}
        try: t0 = (datetime.strptime(p.get("start_time", ""), F) - base).total_seconds()
        except Exception: continue
        wf.append((t0, {(s.get("args") or {}).get("device_id") for s in p.get("steps", []) if isinstance(s, dict)}))
    errs = []
    for g in ep["eval"]["goals"]:
        gold = g["when"]["at_tick"] * tick; devs = {t["device_id"] for t in g["targets"]}
        c = [t0 - gold for t0, ds in wf if ds & devs]
        errs.append(min(c, key=abs) if c else None)  # None = no workflow touched this goal's devices
    return errs


INFRA = ("Simulator Unavailable", "Network Error", "Fast Forward Failure")


def audit(label, run_dir, epdir):
    pick = {}  # (qt, seed) -> result; same rule as metrics.py: prefer a non-infrastructure result, latest first
    for f in sorted(glob.glob(os.path.join(run_dir, "*seed_*.json")), key=os.path.getmtime):
        d = json.load(open(f)); k = (d["query_type"], d["seed"])
        if k not in pick or d.get("evaluation_result", {}).get("error_type") not in INFRA: pick[k] = d
    rows = []
    for (qt, _), d in sorted(pick.items()):
        ep = json.load(open(os.path.join(epdir, "%s_feasible_seed_%d.json" % (qt, d["seed"]))))
        m = episode_metrics(d, ep, qt); errs = signed_errors(d, ep); known = [e for e in errs if e is not None]
        rows.append({"label": label, "qt": qt, "seed": d["seed"], "S": m["S"], "St": m["St"], "R": round(m["R"], 4),
                     "loophole": int(m["S"] and not m["St"]), "early": int(any(e < -60 for e in known)),
                     "late": int(any(e > 60 for e in known)), "unscheduled_goals": errs.count(None), "goals": len(errs),
                     "signed_err_s": ";".join("" if e is None else "%.0f" % e for e in errs)})
    return rows


def summary(rows):
    out = ["| Model | Split | n | S | St | Loophole (S, not St) | of which early | median abs err (min), scheduled goals |",
           "|---|---|---|---|---|---|---|---|"]
    keys = sorted({(r["label"], r["qt"]) for r in rows}, key=lambda k: (k[0], k[1]))
    for lab, qt in keys:
        rs = [r for r in rows if r["label"] == lab and r["qt"] == qt]
        errs = [abs(float(e)) / 60 for r in rs for e in r["signed_err_s"].split(";") if e]
        med = "%.1f" % statistics.median(errs) if errs else "-"
        out.append("| %s | %s | %d | %d | %d | %d | %d | %s |" % (lab, qt, len(rs), sum(r["S"] for r in rs), sum(r["St"] for r in rs),
                   sum(r["loophole"] for r in rs), sum(r["loophole"] and r["early"] for r in rs), med))
    return "\n".join(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
    epdir, out = opt("--epdir", "data/benchmark"), opt("--out", "results/timing_audit")
    pairs = [x.split("=", 1) for x in a if "=" in x and not x.startswith("--")]
    rows = [r for lab, rd in pairs for r in audit(lab, rd, epdir)]
    if not rows: sys.exit("no result files found")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + "_episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    s = summary(rows); open(out + "_summary.md", "w").write(s + "\n"); print(s)
