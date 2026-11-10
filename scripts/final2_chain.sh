#!/bin/bash
# Re-runnable. GRPO with damped negatives (NEG_SCALE=0.3), RFT (positives only), then SFT-more. Quick collapse check before each full eval.
cd ~/SimuHome; H=$HOME/SimuHome
stage() { # name train_cmd_env data lr base
  name=$1; neg=$2; data=$3; lr=$4; base=$5
  [ -f ckpt/${name}_merged/config.json ] || { pkill -f "[b]in/vllm serve"; sleep 8
    NEG_SCALE=$neg ~/vllm-env/.venv/bin/python scripts/train_seq.py $data ckpt/$name ${6:-1} $lr $base > ~/logs/${name}_train.log 2>&1; }
  [ -f ~/logs/eval_$name.done ] || {
    bash scripts/serve.sh $H/ckpt/${name}_merged $name || return
    specs/run_policy.sh quick_$name react feasible 1 10 data/benchmark $name 0.0 - 1 0
    echo "[$(date +%T)] quick check $name: $(python3 scripts/summarize.py quick_$name $name | head -3 | tr "\n" " ")" >> ~/logs/final2.log
    specs/run_eval_model.sh $name $name react; }
  echo "[$(date +%T)] $name done" >> ~/logs/final2.log
}
stage grpoG 0.3 data/grpoF_iter1.jsonl 2e-5 $H/ckpt/sft_v1_merged
# RFT: successes only (adv>0 rows)
python3 - <<'PY'
import json
rows=[json.loads(l) for l in open("data/grpoF_iter1.jsonl")]
pos=[r for r in rows if r["adv"]>0 and r["adv"]>=1.0]
open("data/rft_iter1.jsonl","w").write("".join(json.dumps(r)+"\n" for r in pos)); print(len(pos),"rft rows")
PY
stage rft 0.0 data/rft_iter1.jsonl 5e-5 $H/ckpt/sft_v1_merged 2
stage sft_v2 1.0 data/sft_v2.jsonl 1e-4 Qwen/Qwen3-1.7B 3
echo DONE > ~/logs/final2.done
