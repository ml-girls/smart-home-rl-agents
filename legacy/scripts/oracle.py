"""Programmatic expert for qt4-1 feasible: build recipes from the goal asserts, schedule them, score with the official evaluator.
usage: oracle.py <episode_dir> <lo_seed> <hi_seed> <port> <out.json>"""
import json, os, subprocess, sys, time, glob
from datetime import datetime, timedelta
sys.path.insert(0, ".")
os.environ.setdefault("EVAL_CHECKPOINT_STRIDE", "50")
from src.clients.smarthome_client import SmartHomeClient
from src.pipelines.episode_evaluation.qt4 import feasible as ev

F = "%Y-%m-%d %H:%M:%S"

def recipe(device_id, attr, value):
    ep_id, cluster, name = attr.split(".")
    ep_id = int(ep_id)
    def cmd(cl, c, args=None): return {"tool": "execute_command", "args": {"device_id": device_id, "endpoint_id": ep_id, "cluster_id": cl, "command_id": c, "args": args or {}}}
    def wr(cl, a, v): return {"tool": "write_attribute", "args": {"device_id": device_id, "endpoint_id": ep_id, "cluster_id": cl, "attribute_id": a, "value": v}}
    if attr.endswith("OnOff.OnOff"): return [cmd("OnOff", "On" if value else "Off")]
    if name == "CurrentLevel": return [cmd("LevelControl", os.getenv("LEVEL_CMD", "MoveToLevel"), {"Level": value})]
    if name == "TemperatureSetpoint": return [cmd("TemperatureControl", "SetTemperature", {"target_temperature": value})]
    if name == "CurrentState": return ([cmd("OnOff", "On")] if value == 0 else []) + [cmd("MediaPlayback", {0: "Play", 1: "Pause", 2: "Stop"}[value])]
    return [wr(cluster, name, value)]

def build_steps(goal):
    steps = []
    for t in goal["targets"]:
        order = sorted(t["asserts"], key=lambda a: 0 if a["attribute"].endswith("OnOff.OnOff") else 1)
        for a in order: steps += recipe(t["device_id"], a["attribute"], a["value"])
    return steps

out_path = sys.argv[5]
port = int(sys.argv[4])
proc = subprocess.Popen([sys.executable, "-m", "src.simulator.api.app"], env=dict(os.environ, SERVER_PORT=str(port)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
c = SmartHomeClient(base_url="http://127.0.0.1:%d/api" % port, timeout=30)
for _ in range(60):
    try:
        if c.health(): break
    except Exception: pass
    time.sleep(1)
res = {}
for seed in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    fp = os.path.join(sys.argv[1], "qt4-1_feasible_seed_%d.json" % seed)
    if not os.path.exists(fp): continue
    ep = json.load(open(fp)); cfg = ep["initial_home_config"]; base = datetime.strptime(cfg["base_time"], F)
    try:
        c.reset_simulation(cfg)
        invoked = [{"tool": "get_room_devices", "params": {"room_id": r["params"]["room_id"]}, "outcome": {"ok": True, "status_code": 200, "error_type": None}} for r in ep["eval"]["required_actions"]]
        for g in ep["eval"]["goals"]:
            steps = build_steps(g); st = (base + timedelta(minutes=g["when"]["at_minutes"])).strftime(F)
            r = c.schedule_workflow(st, steps)
            invoked.append({"tool": "schedule_workflow", "params": {"start_time": st, "steps": steps}, "outcome": {"ok": True, "status_code": 200, "error_type": None}})
        final = c.get_home_state().get("data", {})
        payload = {"episode": ep, "final_home_state": final, "client": c, "tools_invoked": invoked}
        er = ev.evaluate(payload, [])
        res[seed] = {"score": er.get("score"), "satisfied": er.get("satisfied_goals"), "total": er.get("total_goals"), "err": er.get("error_type"),
                     "types": [t["device_type"] for g in ep["eval"]["goals"] for t in g["targets"]], "goal_ok": [d["satisfied"] for d in er.get("goals_eval", [])],
                     "goal_types": [g["targets"][0]["device_type"] for g in ep["eval"]["goals"]]}
    except Exception as e:
        res[seed] = {"score": -9, "err": repr(e)[:200]}
    json.dump(res, open(out_path, "w"))
proc.terminate()
print("done", len(res))
