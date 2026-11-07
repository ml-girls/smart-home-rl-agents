"""First-pass partial-credit reward for SimuHome QT4 feasible episodes (DRAFT — weights not final).

R = r_succ + ALPHA * (W_REQ*r_req + W_VALID*r_valid + W_GOAL*r_goal + W_TIME*r_time)

  r_succ  1 if SimuHome's evaluator scores the episode a success, else 0
  r_req   fraction of the episode's required_actions the agent invoked
  r_valid fraction of the agent's turns that parsed as a valid tool call
  r_goal  fraction of goals whose device state was correct in the goal's time window
  r_time  per goal: exp(-max(0, |t_sched - t_goal| - tol) / sigma), using the scheduled
          start_time closest to the goal among workflows touching the goal's device; 0 if none.
          sigma = max(120 s, 0.2 * goal offset from base_time), so far-future goals still get
          graded near-miss credit. Workflow steps are read from "steps" or "tool_call" (the
          one-shot demo's key). Unparseable start_time (e.g. "... + 10 minutes") counts as none.

r_time only applies to QT4-1 (absolute/relative clock times). QT4-2 goals are relative to an
anchor event whose tick the agent cannot know in advance, so for any other query type r_time
is None and W_REQ/W_VALID/W_GOAL are renormalised to sum to W_REQ+W_VALID+W_GOAL+W_TIME.

ALPHA < 1 so any full success outranks any partial attempt. Episodes with no logged
trajectory (crash after 3 invalid outputs, or SimuHome score -1 for hitting max steps
without finish) get R = 0: the evaluator logs no steps or required_actions for them.

Usage (from SimuHome-main/):
  uv run python ../smart-home-rl-agents/rl/reward.py experiments/<run> --episodes data/benchmark
"""
import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

ALPHA, W_REQ, W_VALID, W_GOAL, W_TIME = 0.5, 0.1, 0.1, 0.4, 0.4
SIGMA_MIN_S, SIGMA_FRAC = 120.0, 0.2  # near-miss scale: max(2 min, 20% of goal offset)
TICKS_PER_S = 10  # SimuHome tick_interval = 0.1 s


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def time_score(result: dict, episode: dict) -> float:
    base = _ts(episode["initial_home_config"]["base_time"])
    scheduled = []  # (seconds after base, device ids touched)
    for step in result.get("steps", []):
        if step["action"] != "schedule_workflow":
            continue
        inp = step["action_input"]
        try:
            t = (_ts(inp["start_time"]) - base).total_seconds()
        except (KeyError, ValueError, TypeError):
            continue
        calls = inp.get("steps") or inp.get("tool_call") or []
        devices = {(s.get("args") or {}).get("device_id") for s in calls if isinstance(s, dict)}
        scheduled.append((t, devices))
    goals = episode["eval"]["goals"]
    total = 0.0
    for g in goals:
        t_goal = g["when"]["at_tick"] / TICKS_PER_S
        tol = g["when"]["tolerance_ticks"] / TICKS_PER_S
        devs = {tg["device_id"] for tg in g["targets"]}
        errs = [abs(t - t_goal) for t, d in scheduled if d & devs]
        if errs:
            total += math.exp(-max(0.0, min(errs) - tol) / max(SIGMA_MIN_S, SIGMA_FRAC * t_goal))
    return total / len(goals) if goals else 0.0


def reward(result: dict, episode: dict) -> dict:
    ev = result.get("evaluation_result", {})
    steps, raw = result.get("steps", []), result.get("raw_responses", [])
    timed = (episode.get("meta") or {}).get("query_type", result.get("query_type")) == "qt4-1"
    if not steps:  # crash / score -1: no trajectory logged
        return {"R": 0.0, "succ": 0, "req": 0.0, "valid": 0.0, "goal": 0.0, "time": 0.0 if timed else None}
    req = ev.get("required_actions", [])
    parts = {
        "succ": int(ev.get("score") == 1),
        "req": sum(r["invoked"] for r in req) / len(req) if req else 1.0,
        "valid": len(steps) / max(len(raw), len(steps)),
        "goal": (ev.get("satisfied_goals") or 0) / ev["total_goals"] if ev.get("total_goals") else 0.0,
        "time": time_score(result, episode) if timed else None,
    }
    partial = W_REQ * parts["req"] + W_VALID * parts["valid"] + W_GOAL * parts["goal"]
    if timed:
        partial += W_TIME * parts["time"]
    else:
        partial *= (W_REQ + W_VALID + W_GOAL + W_TIME) / (W_REQ + W_VALID + W_GOAL)
    parts["R"] = parts["succ"] + ALPHA * partial
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", required=True, help="dir holding the episode JSONs")
    args = ap.parse_args()
    by_model: dict[str, list[dict]] = {}
    for f in sorted(Path(args.run_dir).rglob("*_seed_*.json")):
        ep_file = Path(args.episodes) / f.name
        if ep_file.exists():
            by_model.setdefault(f.parent.name, []).append(
                reward(json.loads(f.read_text()), json.loads(ep_file.read_text())))
    for model, rs in by_model.items():
        R = [r["R"] for r in rs]
        mean = {k: round(statistics.mean(v), 3) if (v := [r[k] for r in rs if r[k] is not None]) else None
                for k in rs[0]}
        print(f"{model}: n={len(rs)} distinct R values={len({round(x, 3) for x in R})} "
              f"nonzero={sum(x > 0 for x in R)} stdev={statistics.pstdev(R):.3f} means={mean}")


if __name__ == "__main__":
    main()
