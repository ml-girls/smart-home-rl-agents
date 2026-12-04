"""Per-episode success restricted to validated (unambiguous) dev seeds, for every dev run: writes results/valid_subset.json."""
import glob, json, os
valid = set(int(x) for x in open("results/valid_dev_seeds.txt").read().split(","))
out = {}
for d in sorted(glob.glob("experiments/*dev*_qt4-1_s1")):
    tag = os.path.basename(d).rsplit("_qt4-1_s1", 1)[0]
    if not tag.startswith(("pscr_", "s2dev", "s3")): continue
    pick = {}
    for f in sorted(glob.glob("experiments/%s_qt4-1_s*/*/*seed_*.json" % tag), key=os.path.getmtime):
        pick[int(f.split("seed_")[1].split(".")[0])] = f
    seeds = [s for s in pick if s in valid]
    if not seeds: continue
    S = sum(json.load(open(pick[s])).get("evaluation_result", {}).get("score") == 1 for s in seeds)
    out[tag] = {"S": S, "n_ran": len(seeds)}
json.dump(out, open("results/valid_subset.json", "w"), indent=1); print(len(out), "runs")
