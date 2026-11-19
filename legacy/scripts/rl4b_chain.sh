#!/bin/bash
# After SFT: 4 GRPO iterations, dev-based checkpoint selection, full benchmark eval of the best RL checkpoint, metrics, report assets.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; ITERS=${ITERS:-4}
while [ ! -f ~/logs/sft4b.done ]; do sleep 60; done
scripts/rl4b_loop.sh rl4b $H/ckpt/sft4b_merged $ITERS 2101 24 8
# dev eval of the policy after the last update
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve_lora.sh $H/ckpt/sft4b_merged sft policy $H/ckpt/rl4b_i$ITERS 8001 0.85 || exit 1
SEEDS=$(seq -s, 3001 3040) QT=qt4-1 PORT=8001 specs/run_policy.sh rl4bi$((ITERS+1))dev_qt4-1_s1 react feasible 0 0 data/dev policy 0.0 - 50 0
uv run python scripts/metrics.py rl4bi$((ITERS+1))dev policy qt4-1 --epdir data/dev | head -1 >> ~/logs/rl4b.log
# pick best RL checkpoint k in 1..ITERS: dev metrics of policy k live in rl4bi{k+1}dev
best=$(python3 - <<PY
import json,os
c=[]
for k in range(1, $ITERS+1):
    p="results/metrics_rl4bi%ddev.json" % (k+1)
    if os.path.exists(p):
        m=json.load(open(p))["qt4-1"]; c.append((m["S"], m["Rbar"], k))
print(max(c)[2] if c else $ITERS)
PY
)
echo "[$(date +%T)] best RL checkpoint by dev: iteration $best" >> ~/logs/rl4b.log
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve_lora.sh $H/ckpt/sft4b_merged sft rl4bfinal $H/ckpt/rl4b_i$best 8001 0.85 || exit 1
specs/run_eval_splits.sh rl4bfinal rl4bfinal 8001
for spec in "base_q4b qwen3-4b" "sft4b sft4b" "rl4bfinal rl4bfinal"; do set -- $spec; uv run python scripts/metrics.py $1 $2 >> ~/logs/final_metrics.log 2>&1; done
~/vllm-env/.venv/bin/python scripts/make_report_assets.py rl4b >> ~/logs/final_metrics.log 2>&1
echo DONE > ~/logs/rl4b_main.done
