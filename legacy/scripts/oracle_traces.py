"""Replay programmatic expert actions through the real ReAct agent so traces/observations are authentic.
usage: oracle_traces.py <shard_name> <episode_dir> <lo> <hi> <port>"""
import json, os, subprocess, sys, time
from datetime import datetime, timedelta
sys.path.insert(0, ".")
os.environ.setdefault("EVAL_CHECKPOINT_STRIDE", "50")
from src.agents.providers.base import LLMProvider, _normalize_messages
from src.clients.smarthome_client import SmartHomeClient
from src.pipelines.episode_evaluation.runner import run_single_config
import importlib.util
spec = importlib.util.spec_from_file_location("oracle", "scripts/oracle.py")
src = open("scripts/oracle.py").read().split("out_path = sys.argv[5]")[0]  # reuse recipe/build_steps only
ns = {"__name__": "oracle_lib"}; exec(compile(src, "oracle_lib", "exec"), ns)
build_steps = ns["build_steps"]; F = ns["F"]

def describe(step):
    a = step["args"]; dev = a["device_id"].replace("_", " ")
    if step["tool"] == "execute_command":
        c = a["command_id"]; extra = ", ".join("%s=%s" % kv for kv in (a.get("args") or {}).items())
        return "%s %s%s" % (c, dev, (" (" + extra + ")") if extra else "")
    return "set %s %s to %s" % (a["attribute_id"], dev, a["value"])

import random

DISCOVER = ["I should first look at which rooms exist before touching any device.", "Let me list the rooms so I only use ids that really exist.",
            "First I confirm the rooms in this home.", "I need the room ids before I can look up devices."]
ROOM = ["Check the devices in the {room} to get the exact device ids.", "Now I list the devices in the {room} to find the right ids.",
        "Looking up the {room} devices so I can use real device ids.", "I need the device ids in the {room}."]
STRUCT = ["Before scheduling, let me look at the structure of {dev} to see which commands it supports.", "I will check what clusters and commands {dev} offers.",
          "To be sure I use a valid command, I inspect {dev} first."]
SCHED = ["The current time is {now}. {m} minutes from now is {st}. I schedule one workflow at that absolute time: {txt}.",
         "Now is {now}; adding {m} minutes gives {st}. Scheduling at {st}: {txt}.",
         "Start time = {now} + {m} min = {st}. The workflow does: {txt}.",
         "Using the current time {now} as reference, {m} minutes later is {st}, so I schedule: {txt}."]
FIN = ["All requested actions are scheduled with absolute times computed from the current time.", "Every request is now queued as a workflow at its computed time.",
       "Everything the user asked for is scheduled, so I can finish."]

def make_plan(ep, rng=None):
    rng = rng or random.Random(0)
    base = datetime.strptime(ep["initial_home_config"]["base_time"], F); plan = []
    if rng.random() < 0.8: plan.append((rng.choice(DISCOVER), "get_rooms", {}))
    for r in ep["eval"]["required_actions"]:
        room = r["params"]["room_id"]
        plan.append((rng.choice(ROOM).format(room=room.replace("_", " ")), "get_room_devices", {"room_id": room}))
    goals = list(ep["eval"]["goals"])
    if rng.random() < 0.7: goals = sorted(goals, key=lambda g: g["when"]["at_minutes"])
    targets = [t["device_id"] for g in goals for t in g["targets"]]
    if targets and rng.random() < 0.4:
        dev = rng.choice(targets); plan.append((rng.choice(STRUCT).format(dev=dev.replace("_", " ")), "get_device_structure", {"device_id": dev}))
    done = []
    for g in goals:
        m = g["when"]["at_minutes"]; st = (base + timedelta(minutes=m)).strftime(F); steps = build_steps(g)
        txt = "; ".join(describe(x) for x in steps)
        plan.append((rng.choice(SCHED).format(now=ep["initial_home_config"]["base_time"], m=m, st=st, txt=txt), "schedule_workflow", {"start_time": st, "steps": steps}))
        done.append("%s at %s" % (txt, st))
    plan.append((rng.choice(FIN), "finish", {"answer": "I scheduled: " + " | ".join(done) + "."}))
    return plan

class ScriptedLLM(LLMProvider):
    model = "oracle"
    def __init__(self, plan, trace_file): self.plan, self.i, self.trace_file = plan, 0, trace_file
    def generate(self, messages, response_format=None):
        th, act, ai = self.plan[self.i]; self.i += 1
        text = json.dumps({"thought": th, "action": act, "action_input": json.dumps(ai)})
        with open(self.trace_file, "a") as fh: fh.write(json.dumps({"messages": _normalize_messages(messages), "response": text}) + "\n")
        return text

shard, ep_dir, lo, hi, port = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
os.makedirs("traces", exist_ok=True); out_dir = "experiments/%s/oracle" % shard; os.makedirs(out_dir, exist_ok=True)
trace_file = "traces/%s.jsonl" % shard; open(trace_file, "w").close()
proc = subprocess.Popen([sys.executable, "-m", "src.simulator.api.app"], env=dict(os.environ, SERVER_PORT=str(port)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base_url = "http://127.0.0.1:%d/api" % port; c = SmartHomeClient(base_url=base_url, timeout=30)
for _ in range(60):
    try:
        if c.health(): break
    except Exception: pass
    time.sleep(1)
ok = n = 0
for seed in range(lo, hi + 1):
    fp = os.path.join(ep_dir, "qt4-1_feasible_seed_%d.json" % seed)
    if not os.path.exists(fp): continue
    ep = json.load(open(fp)); n += 1
    try:
        out = run_single_config(cfg_path=fp, base_url=base_url, timeout=30, max_steps=20, agent_strategy="react", main_llm=ScriptedLLM(make_plan(ep, random.Random(seed)), trace_file), judge_llms=[])
        json.dump(out, open("%s/qt4-1_feasible_seed_%d.json" % (out_dir, seed), "w")); ok += out["evaluation_result"].get("score") == 1
    except Exception as e:
        print("seed", seed, "error", repr(e)[:160], flush=True)
print("shard", shard, "episodes", n, "success", ok, flush=True)
proc.terminate()
