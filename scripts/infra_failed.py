"""Print seeds whose latest result is an infrastructure error (simulator/network), one per line. usage: infra_failed.py <glob_dir_pattern>"""
import glob, json, sys, os
INFRA = ("Simulator Unavailable", "Network Error", "Fast Forward Failure")
best = {}
for f in sorted(glob.glob(sys.argv[1] + "/*seed_*.json"), key=os.path.getmtime):
    seed = int(f.split("seed_")[1].split(".")[0]); er = json.load(open(f)).get("evaluation_result", {})
    infra = er.get("error_type") in INFRA or er.get("error_category") == "infra" and "explicit finish" not in str(er.get("detail"))
    if er.get("error_type") == "Context Overflow":
        infra = False
    best[seed] = infra
for s, bad in sorted(best.items()):
    if bad: print(s)
