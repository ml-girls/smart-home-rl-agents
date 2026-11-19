#!/bin/bash
# Light-SFT (128 expert episodes) -> benchmark eval -> 4 GRPO iterations -> dev selection -> benchmark eval of best RL.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; ITERS=${ITERS:-4}
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve2.sh $H/ckpt/lite128_merged lite128 8001 0.85 || exit 1
specs/run_eval_splits.sh litesft lite128 8001 qt4-1
echo "[$(date +%T)] litesft bench: $(uv run python scripts/metrics.py litesft lite128 qt4-1 | head -1 | cut -c1-120)" >> ~/logs/lite.log
echo "[$(date +%T)] lite RL start" >> ~/logs/lite.log
LR=${LR:-3e-5} scripts/rl4b_loop.sh lite $H/ckpt/lite128_merged $ITERS 2201 24 8
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve_lora.sh $H/ckpt/lite128_merged sft policy $H/ckpt/lite_i$ITERS 8001 0.85 || exit 1
SEEDS=$(seq -s, 3001 3040) QT=qt4-1 PORT=8001 specs/run_policy.sh litei$((ITERS+1))dev_qt4-1_s1 react feasible 0 0 data/dev policy 0.0 - 50 0
echo "[$(date +%T)] it$((ITERS+1)) dev: $(uv run python scripts/metrics.py litei$((ITERS+1))dev policy qt4-1 --epdir data/dev | head -1)" >> ~/logs/rl4b.log
best=$(python3 - <<PY
import json,os
c=[]
for k in range(1, $ITERS+1):
    p="results/metrics_litei%ddev.json" % (k+1)
    if os.path.exists(p):
        m=json.load(open(p))["qt4-1"]; c.append((m["S"], m["Rbar"], k))
print(max(c)[2] if c else $ITERS)
PY
)
echo "[$(date +%T)] lite best RL checkpoint by dev: iteration $best" >> ~/logs/lite.log
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve_lora.sh $H/ckpt/lite128_merged sft litefinal $H/ckpt/lite_i$best 8001 0.85 || exit 1
specs/run_eval_splits.sh litefinal litefinal 8001 qt4-1
echo "[$(date +%T)] litefinal bench: $(uv run python scripts/metrics.py litefinal litefinal qt4-1 | head -1 | cut -c1-120)" >> ~/logs/lite.log
echo DONE > ~/logs/lite_main.done
