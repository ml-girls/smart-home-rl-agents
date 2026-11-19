#!/bin/bash
# Stage 3: stronger on-policy GRPO from the paper-recipe SFT. Differences vs Stage 1/2: validated (unambiguous) QT4-1 episodes only,
# 16 samples per episode, shaped Eq.1 reward + informative groups + success boost, clip-higher, lr 5e-5 and 2x the update budget (no turn-level credit).
# Dev = validated dev episodes (SFT re-evaluated on the same set). Runs after the matched reward comparison (Stage M).
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log; PY=~/vllm-env/.venv/bin/python
SFT=$H/ckpt/sft4b_paper_merged; ITERS=${ITERS:-4}; N=24
TRAIN_SEEDS=($(tr ',' ' ' < results/valid_train_s3.txt)); DEV_FILE=results/valid_dev_seeds.txt
BENV="REWARD=eq1 ADV=grpo KAPPA=0 SELECT=informative POS_BOOST=0.5 MAX_RECORDS=240 MIN_GROUP=8"
TENV="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.28 EPOCHS=2 ACC=4 MAX_SEQ=240 LOSS_NORM=tokens KL_STOP=0.1"
log() { echo "[$(date +%T)] $*" >> $L; }
killv() { pkill -f "[b]in/vllm serve"; sleep 10; }
devrun() {  # tag model : greedy dev eval on validated dev seeds, 4 shards
  seeds=($(tr ',' ' ' < $DEV_FILE)); n=${#seeds[@]}; per=$(( (n+3)/4 ))
  for s in 0 1 2 3; do
    chunk=$(printf "%s," "${seeds[@]:$((s*per)):$per}"); chunk=${chunk%,}; [ -z "$chunk" ] && continue
    SEEDS=$chunk QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh $1_qt4-1_s$((s+1)) react feasible 0 0 data/dev $2 0.0 - 50 0 &
    sleep 6
  done; wait
  log "DEV(valid) $1: $(NEXP=$n uv run python scripts/metrics.py $1 $2 qt4-1 --epdir data/dev 2>&1 | head -1 | cut -c1-220)"
}

while [ ! -f ~/logs/queue_ab.done ]; do sleep 120; done
log "STAGE3 start (validated episodes, G=16, lr 5e-5, $ITERS iterations): builder='$BENV' trainer='$TENV'"

prev=-
for it in $(seq 1 $((ITERS+1))); do
  killv
  if [ "$prev" = "-" ]; then scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || break; name=sft
  else scripts/serve_lora.sh $SFT sft policy $H/$prev 8001 0.85 || break; name=policy; fi
  if [ "$prev" = "-" ]; then [ -f ~/logs/s3sft.done ] || { devrun s3sft_dev sft; touch ~/logs/s3sft.done; }
  else devrun s3dev$((it-1)) $name; fi
  [ $it -gt $ITERS ] && break
  tag=s3i$it; off=$(( (it-1)*N )); seeds=$(printf "%s," "${TRAIN_SEEDS[@]:$off:$N}"); seeds=${seeds%,}
  log "s3 it$it rollouts (model=$name, $N validated episodes x 16)"
  for wave in 0 1; do
    for j in 1 2 3 4 5 6 7 8; do
      k=$((wave*8+j))
      SEEDS=$seeds QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh ${tag}_j$k react feasible 0 0 data/train2 $name 1.0 $((it*1000+k)) 50 1 &
      sleep 4
    done; wait
  done
  env $BENV uv run python scripts/build_rl_recipe.py data/$tag.jsonl ${tag}_j $name data/train2 >> $L 2>&1
  killv
  [ -s data/$tag.jsonl ] || { log "s3 it$it: no usable groups"; break; }
  env $TENV LOG=results/s3_train_log.jsonl $PY scripts/grpo_train2.py data/$tag.jsonl ckpt/$tag $SFT $( [ "$prev" = "-" ] && echo - || echo $H/$prev ) > ~/logs/${tag}_train.log 2>&1
  [ -f ckpt/$tag/adapter_config.json ] || { log "s3 it$it TRAIN FAILED"; break; }
  log "s3 it$it trained"; prev=ckpt/$tag
done

best=$($PY - <<PY
import json, os
c = []
for k in range(1, $ITERS + 1):
    p = "results/metrics_s3dev%d.json" % k
    if os.path.exists(p): m = json.load(open(p))["qt4-1"]; c.append((m["S"], m["Rbar"], k))
print(max(c)[2] if c else 0)
PY
)
log "STAGE3 best iteration by validated dev: $best"
if [ "$best" != "0" ]; then
  killv; scripts/serve_lora.sh $SFT sft policy $H/ckpt/s3i$best 8001 0.85 && {
    scripts/specs/run_eval_splits.sh s3rl policy 8001
    uv run python scripts/metrics.py s3rl policy >> $L 2>&1; }
fi
killv; log "STAGE3 DONE"; echo DONE > ~/logs/stage3.done
