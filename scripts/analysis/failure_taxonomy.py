"""Failure breakdown: one category per failed episode (first rule that matches), plus an anchor-check flag on QT4-2.

usage: failure_taxonomy.py [--epdir data/benchmark] [--out results/failures] LABEL=RUN_GLOB [LABEL=RUN_GLOB ...]
writes <out>_episodes.csv and <out>_summary.md (counts per label x split), prints the summary.

Categories (S=0 only), checked in this order:
  format_error      evaluator error_type "Model Output Format Error" (3 invalid outputs in a row)
  no_finish         any other evaluator error (score -1: step limit / runtime error / infrastructure)
  gave_up           no schedule_workflow and the final answer declines ("cannot", "unable", ...)
  no_schedule       no schedule_workflow at all (acted immediately or only queried)
  missed_device     some goal target device is in no scheduled workflow
  early / late      every target scheduled, but some goal's closest start is > 60 s before / after gold
  right_time_wrong_action  every goal on time (<= 60 s) yet a goal is unsatisfied: wrong command, argument
                    name or value, or a workflow that failed silently at execution
anchor_checked (QT4-2/3 goals with an anchor appliance): the agent read that appliance's state at least once
(get_attribute / get_all_attributes / get_device_structure on it, get_room_states of its room, or get_home_state). Reported for all episodes.
"""
import csv, glob, json, os, re, sys
sys.path.insert(0, ".")
from scripts.timing_audit import signed_errors, INFRA

DECLINE = re.compile(r"\b(cannot|can't|can not|unable|not able|not possible|impossible)\b", re.I)
STATE_TOOLS = {"get_attribute", "get_all_attributes", "get_device_structure"}  # get_device_structure returns live attribute values (e.g. CountdownTime)


def anchor_checked(d, ep):
    anchors = [g["anchor"] for g in ep["eval"]["goals"] if g.get("anchor")]
    if not anchors: return None
    for i in d.get("tools_invoked", []):
        p = i.get("params") or {}
        if i["tool"] == "get_home_state": return 1
        for a in anchors:
            if (i["tool"] in STATE_TOOLS and p.get("device_id") == a["device_id"]) or \
               (i["tool"] == "get_room_states" and p.get("room_id") == a["room_id"]): return 1
    return 0


def category(d, ep):
    er = d.get("evaluation_result", {})
    if er.get("score") == 1: return "success"
    if er.get("error_type") == "Model Output Format Error": return "format_error"
    if er.get("score") == -1 or er.get("error_type"): return "no_finish"
    wf = [i for i in d.get("tools_invoked", []) if i["tool"] == "schedule_workflow"]
    if not wf: return "gave_up" if DECLINE.search(str(d.get("final_answer") or "")) else "no_schedule"
    sched = {(s.get("args") or {}).get("device_id") for i in wf for s in (i.get("params") or {}).get("steps", []) if isinstance(s, dict)}
    if any(t["device_id"] not in sched for g in ep["eval"]["goals"] for t in g["targets"]): return "missed_device"
    errs = [e for e in signed_errors(d, ep) if e is not None]
    if any(e < -60 for e in errs): return "early"
    if any(e > 60 for e in errs): return "late"
    return "right_time_wrong_action"


CATS = ["success", "format_error", "no_finish", "gave_up", "no_schedule", "missed_device", "early", "late", "right_time_wrong_action"]

if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
    epdir, out = opt("--epdir", "data/benchmark"), opt("--out", "results/failures")
    rows = []
    for lab, pat in [x.split("=", 1) for x in a if "=" in x and not x.startswith("--")]:
        pick = {}
        for f in sorted(glob.glob(os.path.join(pat, "*seed_*.json")), key=os.path.getmtime):
            d = json.load(open(f)); k = (d["query_type"], d["seed"])
            if k not in pick or d.get("evaluation_result", {}).get("error_type") not in INFRA: pick[k] = d
        for (qt, seed), d in sorted(pick.items()):
            ep = json.load(open(os.path.join(epdir, "%s_feasible_seed_%d.json" % (qt, seed))))
            rows.append({"label": lab, "qt": qt, "seed": seed, "category": category(d, ep), "anchor_checked": anchor_checked(d, ep)})
    if not rows: sys.exit("no result files found")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + "_episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ["| Model | Split | n | " + " | ".join(CATS) + " | anchor checked |", "|---" * (len(CATS) + 4) + "|"]
    for lab, qt in sorted({(r["label"], r["qt"]) for r in rows}):
        rs = [r for r in rows if r["label"] == lab and r["qt"] == qt]; an = [r["anchor_checked"] for r in rs if r["anchor_checked"] is not None]
        lines.append("| %s | %s | %d | %s | %s |" % (lab, qt, len(rs), " | ".join(str(sum(r["category"] == c for r in rs)) for c in CATS),
                                                   "%d/%d" % (sum(an), len(an)) if an else "-"))
    s = "\n".join(lines); open(out + "_summary.md", "w").write(s + "\n"); print(s)
