import json, os
used = set(range(2301, 2333)) | set(range(2401, 2497))
for d, out in (("train2", "valid_train_seeds"), ("dev", "valid_dev_seeds")):
    m = json.load(open("/tmp/man_%s.json" % d))
    s = sorted(int(f.rsplit("seed_", 1)[1].split(".")[0]) for f in m["kept"])
    open("results/%s.txt" % out, "w").write(",".join(map(str, s)))
    print(out, len(s))
t = [s for s in json.load(open("/tmp/man_train2.json"))["kept"]]
t = sorted(int(f.rsplit("seed_", 1)[1].split(".")[0]) for f in t)
t = [s for s in t if s not in used]
open("results/valid_train_s3.txt", "w").write(",".join(map(str, t))); print("valid_train_s3", len(t))
