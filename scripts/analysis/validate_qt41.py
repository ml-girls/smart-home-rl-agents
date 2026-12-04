"""Reject QT4-1 episodes whose query, read literally, disagrees with the gold timing.

Literal reading: "N minutes from now" / "in N minutes" is absolute; "N minutes after ..."
is relative to the previously mentioned timing in the text. An episode is kept only if
the sorted literal times equal the sorted gold `at_minutes`.

Usage:
  python validate_qt41.py EPISODE_GLOB [EPISODE_GLOB ...] [--manifest out.json] [--copy-to DIR] [--limit N]
"""
import argparse, glob, json, re, shutil, collections
from pathlib import Path

W = dict(five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12, thirteen=13, fourteen=14,
         fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19, twenty=20, thirty=30)
NUM = r"(\d+|" + "|".join(sorted(W, key=len, reverse=True)) + r"|twenty[ -]\w+)"
PAT = re.compile(NUM + r"[ -]+(?:more\s+)?min(?:ute)?s?\b(?=(.{0,40}))", re.I)


def num(s):
    s = s.lower()
    if s.isdigit(): return int(s)
    if s in W: return W[s]
    p = re.split(r"[ -]", s)
    return 20 + W[p[1]] if p[1] in W else None


def parse(q):
    out = []
    for m in PAT.finditer(q):
        n, tail = num(m.group(1)), m.group(2).lower()
        if n is None: return None
        if re.match(r"\s*(from now|out|from this)", tail): kind = "abs"
        elif re.match(r"\s*(after|later|past|following|on from|beyond)", tail): kind = "rel"
        elif re.search(r"\b(in|at)\s+$", q[max(0, m.start() - 12):m.start()].lower()): kind = "abs"
        else: return None
        out.append((kind, n))
    return out


def classify(ep):
    goals = ep["eval"]["goals"]
    p = parse(ep["query"])
    if p is None or len(p) != len(goals): return "unparseable"
    t, lit = 0, []
    for k, n in p:
        t = n if k == "abs" else t + n
        lit.append(t)
    return "agree" if sorted(lit) == sorted(g["when"]["at_minutes"] for g in goals) else "disagree"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--manifest")
    ap.add_argument("--copy-to")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    files = sorted({f for g in a.globs for f in glob.glob(g)})
    labels = {f: classify(json.load(open(f))) for f in files}
    print(len(files), dict(collections.Counter(labels.values())))
    keep = [f for f in files if labels[f] == "agree"][:a.limit]
    if a.manifest:
        json.dump({"kept": keep, "labels": labels}, open(a.manifest, "w"), indent=1)
    if a.copy_to:
        Path(a.copy_to).mkdir(parents=True, exist_ok=True)
        for f in keep: shutil.copy2(f, a.copy_to)
    print("kept", len(keep))


if __name__ == "__main__":
    main()
