"""Leakage audit: overlap of queries / initial home configs / seeds across SFT traces, RL train pools, dev and benchmark."""
import glob, hashlib, json, re, sys
def norm(q): return re.sub(r"\W+", " ", q.lower()).strip()
def home(ep): return hashlib.md5(json.dumps(ep["initial_home_config"], sort_keys=True).encode()).hexdigest()
def load(pat):
    rows = {}
    for f in sorted(glob.glob(pat)):
        e = json.load(open(f)); s = int(f.rsplit("seed_", 1)[1].split(".")[0])
        rows[(f.split("/")[-1].rsplit("_seed_", 1)[0], s)] = (norm(e["query"]), home(e))
    return rows
bench = load("data/benchmark/*feasible_seed_*.json"); train = load("data/train2/*_seed_*.json"); dev = load("data/dev/*_seed_*.json"); q2 = load("data/train_q2/*_seed_*.json")
sft = set(norm(json.loads(l)["query"]) for l in open("results/datasets/sft_v2.jsonl"))
sets = {"benchmark": bench, "train2": train, "dev": dev, "train_q2": q2}
q = {k: {v[0] for v in d.values()} for k, d in sets.items()}; h = {k: {v[1] for v in d.values()} for k, d in sets.items()}
print("sizes:", {k: len(v) for k, v in sets.items()}, "sft_v2 queries:", len(sft))
for a, b in (("train2", "benchmark"), ("dev", "benchmark"), ("train2", "dev"), ("train_q2", "benchmark")):
    print("%s ∩ %s: queries=%d home_configs=%d" % (a, b, len(q[a] & q[b]), len(h[a] & h[b])))
for k in sets: print("sft_v2 ∩ %s queries: %d" % (k, len(sft & q[k])))
used = {"stage1_pool": set(range(2301, 2333)), "stage2": set(range(2401, 2497)),
        "stage3": set(int(x) for x in open("results/valid_train_s3.txt").read().split(","))}
sft_seeds = {s for (qt, s), v in train.items() if v[0] in sft}
print("train2 seeds whose query is in the SFT traces:", len(sft_seeds))
for n, s in used.items():
    qs = {(qt, x) for (qt, x) in train if x in s}
    print("%s: %d seeds; dev-seed overlap=%d; in-SFT-trace overlap=%d; query∩benchmark=%d; home∩benchmark=%d" % (
        n, len(s), len(s & {x for _, x in dev}), len(s & sft_seeds),
        sum(train[k][0] in q["benchmark"] for k in qs), sum(train[k][1] in h["benchmark"] for k in qs)))
bad = [(k, v[0][:70]) for k, v in dev.items() if v[0] in sft]
print("dev episodes whose query is in the SFT traces:", len(bad), bad[:3])
