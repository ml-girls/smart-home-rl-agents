"""One record per successful episode (last call holds the full conversation). usage: build_sft.py out.jsonl "trace_glob[,..]" """
import collections, glob, json, os, sys
sys.path.insert(0, ".")
from src.agents.tools import TOOL_REGISTRY

out, trace_glob = sys.argv[1], sys.argv[2]
MARK = "This is your actual task"

def query_of(msgs):
    for m in msgs:
        if m["role"] == "user" and MARK in m["content"]:
            for line in m["content"].splitlines():
                if line.startswith("User Query:"):
                    return line[len("User Query:"):].strip()

def valid(resp):
    try:
        d = json.loads(resp); ai = json.loads(d["action_input"]) if d.get("action_input") else {}
        return isinstance(ai, dict) and d["action"] in TOOL_REGISTRY
    except Exception:
        return False

n_ep = n_ok = 0; rows = []
for pat in trace_glob.split(","):
    for f in sorted(glob.glob(pat)):
        run = os.path.splitext(os.path.basename(f))[0]
        score = {}
        for g in glob.glob(f"experiments/{run}/*/*seed_*.json"):
            d = json.load(open(g)); score[d["query"].strip()] = d["evaluation_result"].get("score")
        eps = collections.defaultdict(list)
        for line in open(f):
            r = json.loads(line); q = query_of(r["messages"])
            if q: eps[q].append(r)
        for q, calls in eps.items():
            n_ep += 1
            if score.get(q) != 1 or not all(valid(c["response"]) for c in calls): continue
            n_ok += 1; last = calls[-1]
            rows.append({"messages": last["messages"], "response": last["response"], "adv": 1.0, "query": q})
with open(out, "w") as fh:
    for r in rows: fh.write(json.dumps(r) + "\n")
print(f"episodes_seen={n_ep} success_records={len(rows)}")
