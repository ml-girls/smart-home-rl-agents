#!/bin/bash
# Continue light-SFT RL from lite_i2 with more updates per iteration (all rollouts, higher LR).
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; ITERS=${ITERS:-2}
LR=8e-5 MAX_SEQ=192 scripts/rl4b_loop2.sh litec $H/ckpt/lite128_merged $ITERS 2249 24 8
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve_lora.sh $H/ckpt/lite128_merged sft policy $H/ckpt/litec_i$ITERS 8001 0.85 || exit 1
SEEDS=$(seq -s, 3001 3040) QT=qt4-1 PORT=8001 specs/run_policy.sh litec$((ITERS+1))dev_qt4-1_s1 react feasible 0 0 data/dev policy 0.0 - 50 0
echo "[$(date +%T)] litec it$((ITERS+1)) dev: $(uv run python scripts/metrics.py litec$((ITERS+1))dev policy qt4-1 --epdir data/dev | head -1)" >> ~/logs/rl4b.log
best=$(python3 - <<PY
import json,os
c=[]
for k in range(0, $ITERS+1):
    p="results/metrics_litec%ddev.json" % (k+1)
    if os.path.exists(p):
        m=json.load(open(p))["qt4-1"]; c.append((m["S"], m["Rbar"], k))
print(max(c)[2] if c else $ITERS)
PY
)
echo "[$(date +%T)] litec best checkpoint by dev: litec_i$best" >> ~/logs/lite.log
pkill -f "[b]in/vllm serve"; sleep 8
scripts/serve_lora.sh $H/ckpt/lite128_merged sft litecfinal $H/ckpt/litec_i$best 8001 0.85 || exit 1
specs/run_eval_splits.sh litecfinal litecfinal 8001 qt4-1
echo "[$(date +%T)] litecfinal bench: $(uv run python scripts/metrics.py litecfinal litecfinal qt4-1 | head -1 | cut -c1-120)" >> ~/logs/lite.log
echo DONE > ~/logs/litec_main.done
