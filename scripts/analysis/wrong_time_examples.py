"""Auto-generate results/wrong_time_examples.md: benchmark successes that fired at the wrong time (non-strict), with one concrete worked example."""
import glob, json, os
from datetime import datetime
F = "%Y-%m-%d %H:%M:%S"
ARMS = [("Base Qwen3-4B", "pbase", "base"), ("SFT (paper recipe)", "psft4t", "sft")] + [("GRPO %s, replicate %d" % (n, r), "ps2%s%d" % (a, r), "policy") for r in (1, 2) for n, a in (("A outcome-only", "A"), ("B partial-credit", "B"), ("C timing-aware", "C"))] + [("GRPO Stage 3", "s3rl", "policy")]

def analyse(tag, model, qt):
    out = []
    for f in sorted(glob.glob("experiments/%s_%s_*/%s/*seed_*.json" % (tag, qt, model))):
        d = json.load(open(f))
        if d.get("evaluation_result", {}).get("score") != 1: continue
        seed = int(f.split("seed_")[1].split(".")[0]); ep = json.load(open("data/benchmark/%s_feasible_seed_%d.json" % (qt, seed)))
        tick = float(ep["initial_home_config"].get("tick_interval", 0.1)); base = datetime.strptime(ep["initial_home_config"]["base_time"], F)
        wf = []
        for i in d.get("tools_invoked", []):
            if i["tool"] != "schedule_workflow": continue
            p = i.get("params") or {}
            try: wf.append(((datetime.strptime(p["start_time"], F) - base).total_seconds(), {(s.get("args") or {}).get("device_id") for s in p.get("steps", []) if isinstance(s, dict)}))
            except Exception: pass
        worst = None; strict = True
        for g in ep["eval"]["goals"]:
            gold = g["when"]["at_tick"] * tick; devs = {t["device_id"] for t in g["targets"]}
            c = [t0 - gold for t0, ds in wf if ds & devs]
            if not c: strict = False; continue
            e = min(c, key=abs)
            if abs(e) > 60: strict = False
            if worst is None or abs(e) > abs(worst[0]): worst = (e, g, gold, [t0 for t0, ds in wf if ds & devs and abs(t0 - gold - e) < 1][:1])
        out.append(dict(seed=seed, query=ep["query"], strict=strict, worst=worst))
    return out

lines = ["# Successes that ran at the wrong time", "",
         "The SimuHome evaluator checks device state only in a +-30 s window around the gold time, so a persistent goal (e.g. \"power on\") is also satisfied by an action "
         "that fired much earlier. *Strict* success additionally requires every scheduled start within 60 s of the gold time.", "",
         "| Model | Split | Benchmark successes | of which strict | counted as success but wrong time |", "|---|---|---|---|---|"]
example = None
for name, tag, model in ARMS:
    for qt in ("qt4-1", "qt4-2", "qt4-3"):
        items = analyse(tag, model, qt)
        if not glob.glob("experiments/%s_%s_*/%s" % (tag, qt, model)): continue
        s = sum(i["strict"] for i in items)
        lines.append("| %s | %s | %d | %d | %d |" % (name, qt.upper(), len(items), s, len(items) - s))
        if example is None and tag == "psft4t" and qt == "qt4-2":
            bad = [i for i in items if not i["strict"] and i["worst"]]
            if bad: example = max(bad, key=lambda i: abs(i["worst"][0]))
if example:
    e, g, gold, sched = example["worst"]; a = g.get("anchor") or {}; w = g["when"]; base_min = (sched[0] - e) / 60 if sched else None
    lines += ["", "## Worked example (QT4-2, SFT, seed %d)" % example["seed"], "",
              "> %s" % example["query"], "",
              "- The anchor event (`%s`) finishes at minute %d; the goal is %d minutes %s it, so the gold time is **minute %d**." % (
                  a.get("device_id", "anchor device"), w.get("reference_minutes", 0), w.get("offset_minutes", 0), w.get("relation", "after"), round(gold / 60)),
              "- The agent scheduled the actions for **minute %d** (%.0f minutes %s)." % (round(sched[0] / 60), abs(e) / 60, "early" if e < 0 else "late") if sched else "- The agent's schedule is not available.",
              "- The benchmark still scored it **success (score = 1)** because the target devices stay on once switched on, so the state checked at the gold time was already correct.",
              "- Strict timing success: **fail**."]
open("results/wrong_time_examples.md", "w").write("\n".join(lines) + "\n"); print("wrote results/wrong_time_examples.md")
