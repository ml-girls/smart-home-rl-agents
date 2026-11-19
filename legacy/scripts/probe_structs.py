import json, glob, os, subprocess, sys, time
sys.path.insert(0, ".")
from src.clients.smarthome_client import SmartHomeClient
port = 9201
env = dict(os.environ, SERVER_PORT=str(port))
proc = subprocess.Popen([sys.executable, "-m", "src.simulator.api.app"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
c = SmartHomeClient(base_url="http://127.0.0.1:%d/api" % port, timeout=20)
for _ in range(60):
    try:
        if c.health(): break
    except Exception: pass
    time.sleep(1)
want = ["dimmable_light", "freezer", "refrigerator", "heat_pump", "tv", "air_conditioner"]
seen = set()
for f in sorted(glob.glob("data/train_episodes/*.json")):
    ep = json.load(open(f))
    for g in ep["eval"]["goals"]:
        for t in g["targets"]:
            dt = t["device_type"]
            if dt in want and dt not in seen:
                seen.add(dt)
                c.reset_simulation(ep["initial_home_config"])
                st = c.get_structure(t["device_id"])
                print("=====", dt, t["device_id"], "asserts:", [(a["attribute"], a["value"]) for a in t["asserts"]])
                data = st.get("data", st)
                print(json.dumps(data)[:1800])
proc.terminate()
