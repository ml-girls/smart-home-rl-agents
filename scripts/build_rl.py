"""GRPO data: group rollouts per query, advantage=(r-mean)/std. usage: build_rl.py out.jsonl "trace_glob" [min_group]"""
import collections, glob, json, os, statistics as st, sys
out, trace_glob = sys.argv[1], sys.argv[2]
min_group = int(sys.argv[3]) if len(sys.argv) > 3 else 4
MARK = "This is your actual task"

def query_of(msgs):
    for m in msgs:
        if m["role"] == "user" and MARK in m["content"]:
            for line in m["content"].splitlines():
                if line.startswith("User Query:"): return line[len("User Query:"):].strip()

def reward(er):
    detail = (er.get("detail") or "") + (er.get("error_detail") or "")
    model_fault = er.get("error_type") in ("Model Output Format Error", "Context Overflow") or "explicit finish" in detail
    if er.get("score") == -1 and not model_fault:
        return None  # simulator/infrastructure failure: not the policy's fault
    if er.get("score") == -1:
        return -0.2  # stalling without finishing or overflowing context is the policy's fault
    if er.get("score") == 1: return 1.0
    tot = er.get("total_goals") or 0
    r = 0.3 * (er.get("satisfied_goals", 0) / tot) if tot else 0.0
    r -= 0.1 if er.get("error_type") == "Model Output Format Error" else 0.0
    if os.getenv("SHAPE_REQ") and er.get("required_actions"):  # small credit for the required discovery calls (RL-from-base ablation)
        ra = er["required_actions"]; r += 0.1 * sum(1 for a in ra if a.get("invoked")) / len(ra)
    return r

groups = collections.defaultdict(list)
for pat in trace_glob.split(","):
    for f in sorted(glob.glob(pat)):
        run = os.path.splitext(os.path.basename(f))[0]
        res = {}
        for g in glob.glob(f"experiments/{run}/*/*seed_*.json"):
            d = json.load(open(g)); res[d["query"].strip()] = d["evaluation_result"]
        eps = collections.defaultdict(list)
        for line in open(f):
            r = json.loads(line); q = query_of(r["messages"])
            if q: eps[q].append(r)
        for q, calls in eps.items():
            if q in res and (rw := reward(res[q])) is not None:
                groups[q].append((rw, calls[-1], res[q].get("score") == 1))
rows = []; n_groups = n_used = succ = tot = 0
for q, g in groups.items():
    n_groups += 1; rs = [x[0] for x in g]; succ += sum(x[2] for x in g); tot += len(g)
    if len(g) < min_group or st.pstdev(rs) < 1e-3: continue
    n_used += 1; mu, sd = st.mean(rs), st.pstdev(rs)
    for rw, last, _ in g:
        rows.append({"messages": last["messages"], "response": last["response"], "adv": max(-2.0, min(2.0, (rw - mu) / (sd + 1e-6))), "query": q})
with open(out, "w") as fh:
    for r in rows: fh.write(json.dumps(r) + "\n")
print(f"groups={n_groups} used={n_used} rollouts={tot} mean_success={succ/max(tot,1):.3f} records={len(rows)}")
