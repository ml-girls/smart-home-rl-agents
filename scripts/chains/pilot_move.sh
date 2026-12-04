#!/bin/bash
# Policy-movement pilot. One update from the Stage-1 R0 data with a more aggressive recipe (more optimizer steps, higher lr, 2 epochs, KL early-stop guard),
# then gate the A/B/C queue settings on how far it moved and whether dev held up. The same settings are then used for every arm.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log; PY=~/vllm-env/.venv/bin/python
SFT=$H/ckpt/sft4b_paper_merged; DEV_LO=3001; DEV_N=80
log() { echo "[$(date +%T)] $*" >> $L; }
killv() { pkill -f "[b]in/vllm serve"; sleep 10; }

# stop the running A/B/C queue (arm A replicate 1 started with the low-movement settings) and remove its partial outputs
pkill -f "bin/bash scripts/chains/[q]ueue_ab"; pkill -f "bin/bash scripts/chains/[s]tage2_ab"; sleep 1
pkill -f "[g]rpo_train2.py"; pkill -f "[s]pecs/run_policy.sh"; pkill -f "[s]imuhome eval-start"; killv
rm -rf experiments/s2A1* traces/s2A1* ckpt/s2A1* data/s2A1* results/metrics_s2A1* results/s2A1_train_log.jsonl ~/logs/s2A1* 2>/dev/null
rm -f ~/logs/queue_ab.done ~/logs/move_T0.txt results/pilot_move_log.jsonl

TRY="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=2 ACC=2 MAX_SEQ=120 LOSS_NORM=tokens KL_STOP=0.03"
log "MOVE pilot start (R11): $TRY on data/pscr_r0_base.jsonl"
env $TRY SEED=0 LOG=results/pilot_move_log.jsonl $PY scripts/grpo_train2.py data/pscr_r0_base.jsonl ckpt/pscr_r11_move $SFT - > ~/logs/pilot_move_train.log 2>&1
[ -f ckpt/pscr_r11_move/adapter_config.json ] || { log "MOVE pilot TRAIN FAILED; queue keeps the original recipe"; nohup scripts/chains/queue_ab.sh > ~/logs/queue_ab.out 2>&1 < /dev/null & exit 1; }
STATS=$(python3 - <<PY
import json
r = [json.loads(l) for l in open("results/pilot_move_log.jsonl")]
t = r[-10:]
print("%d %.5f %.4f %.5f" % (len(r), sorted(x["kl"] for x in t)[len(t) // 2], sum(x["clip"] for x in t) / len(t), max(x["kl"] for x in r)))
PY
)
log "MOVE pilot trained: steps/median_kl_last10/clip_last10/kl_max = $STATS"

scripts/serve_lora.sh $SFT sft policy $H/ckpt/pscr_r11_move 8001 0.85
for s in 0 1 2 3; do
  lo=$(( DEV_LO + s*DEV_N/4 )); sd=$(seq -s, $lo $(( lo + DEV_N/4 - 1 )))
  SEEDS=$sd QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh pscr_r11_move_dev_qt4-1_s$((s+1)) react feasible 0 0 data/dev policy 0.0 - 50 0 &
  sleep 6
done; wait
log "DEV pscr_r11_move_dev: $(NEXP=$DEV_N uv run python scripts/metrics.py pscr_r11_move_dev policy qt4-1 --epdir data/dev 2>&1 | head -1 | cut -c1-200)"
killv

LRCHOICE=$(python3 - <<PY
import json
kl = float("$STATS".split()[1]); S = json.load(open("results/metrics_pscr_r11_move_dev.json"))["qt4-1"]["S"]
if S < 8: lr, why = "2.5e-5", "dev collapsed vs SFT (12) -> halve lr"
elif kl < 0.002: lr, why = "1e-4", "policy still barely moved -> double lr"
elif kl > 0.05: lr, why = "3e-5", "KL too large -> lower lr"
else: lr, why = "5e-5", "movement and dev both fine -> keep lr"
print(lr + "|" + why + "|dev S=%d kl=%.4f" % (S, kl))
PY
)
LR=${LRCHOICE%%|*}
echo "LR=$LR BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=2 ACC=2 MAX_SEQ=120 LOSS_NORM=tokens KL_STOP=0.03" > ~/logs/move_T0.txt
log "MOVE gate: $LRCHOICE -> A/B/C recipe: $(cat ~/logs/move_T0.txt)"
nohup scripts/chains/queue_ab.sh > ~/logs/queue_ab.out 2>&1 < /dev/null &
