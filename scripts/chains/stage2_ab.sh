#!/bin/bash
# Controlled reward comparison (midway feedback): Stage-2 on-policy GRPO from the SAME SFT checkpoint with the SAME budget,
# differing ONLY in the reward. Copy of stage2_chain.sh with the recipe forced instead of picked by pick_recipe.py.
# usage: ARM=A scripts/chains/stage2_ab.sh     (A = outcome-only REWARD=bin, B = partial-credit REWARD=eq1, C = timing-aware REWARD=v2)
#        RSEED=2 ARM=A scripts/chains/stage2_ab.sh   (second replicate: new rollout sampling seeds, same episodes and budget)
# Both arms: ITERS iterations x N training episodes x 8 samples, MAX_RECORDS 120 per iteration, same lr/KL/clip,
# POS_BOOST=0 KAPPA=0 SELECT=random, rollout T=1.0. Per arm: dev eval (80 eps) after each iteration, then the
# QT4-1/2/3 benchmark of the best dev iteration (tag ps2<ARM><RSEED>) -> results/metrics_ps2<ARM><RSEED>.json.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log; PY=~/vllm-env/.venv/bin/python
SFT=$H/ckpt/sft4b_paper_merged; DEV_LO=3001; DEV_N=80; ITERS=${ITERS:-3}; N=32; TEMP=1.0; RSEED=${RSEED:-1}
T0="${T0_OVERRIDE:-LR=2e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=1 ACC=8 MAX_SEQ=120 LOSS_NORM=tokens}"  # T0_OVERRIDE: same trainer recipe for all arms
case $ARM in
  A) REW=bin ;;
  B) REW=eq1 ;;
  C) REW=v2 ;;
  *) echo "ARM must be A, B or C"; exit 1 ;;
esac
BENV="REWARD=$REW ADV=grpo KAPPA=0 SELECT=random POS_BOOST=0"; TENV=""
P=s2${ARM}${RSEED}  # tag prefix for this arm/replicate
log() { echo "[$(date +%T)] $*" >> $L; }
killv() { pkill -f "[b]in/vllm serve"; sleep 10; }
devrun() {  # tag model
  for s in 0 1 2 3; do
    lo=$(( DEV_LO + s*DEV_N/4 )); sd=$(seq -s, $lo $(( lo + DEV_N/4 - 1 )))
    SEEDS=$sd QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh $1_qt4-1_s$((s+1)) react feasible 0 0 data/dev $2 0.0 - 50 0 &
    sleep 6
  done; wait
  log "DEV $1: $(NEXP=$DEV_N uv run python scripts/metrics.py $1 $2 qt4-1 --epdir data/dev 2>&1 | head -1 | cut -c1-220)"
}
log "AB start $P: builder='$BENV' iters=$ITERS episodes/iter=$N"
prev=-
for it in $(seq 1 $((ITERS+1))); do
  killv
  if [ "$prev" = "-" ]; then scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || break; name=sft
  else scripts/serve_lora.sh $SFT sft policy $H/$prev 8001 0.85 || break; name=policy; fi
  [ "$prev" != "-" ] && devrun ${P}dev$((it-1)) $name
  [ $it -gt $ITERS ] && break
  tag=${P}i$it; lo=$(( 2401 + (it-1)*N )); seeds=$(seq -s, $lo $((lo+N-1)))  # same training episodes for every arm
  log "$P it$it rollouts (model=$name seeds $lo..$((lo+N-1)))"
  if [ ! -f ~/logs/${tag}.rolldone ]; then
  for j in 1 2 3 4 5 6 7 8; do
    SEEDS=$seeds QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh ${tag}_j$j react feasible 0 0 data/train2 $name $TEMP $((RSEED*100000+it*1000+j)) 50 1 &
    sleep 4
  done; wait; touch ~/logs/${tag}.rolldone
  fi
  env $BENV uv run python scripts/build_rl_recipe.py data/$tag.jsonl ${tag}_j $name data/train2 >> $L 2>&1
  killv
  [ -s data/$tag.jsonl ] || { log "$P it$it: no usable groups"; break; }
  env $T0 $TENV WANDB_NAME="$tag" REWARD="$REW" LOG=results/${P}_train_log.jsonl $PY scripts/grpo_train2.py data/$tag.jsonl ckpt/$tag $SFT $( [ "$prev" = "-" ] && echo - || echo $H/$prev ) > ~/logs/${tag}_train.log 2>&1
  [ -f ckpt/$tag/adapter_config.json ] || { log "$P it$it TRAIN FAILED"; break; }
  log "$P it$it trained"; prev=ckpt/$tag
done

best=$($PY - <<PY
import json, os
c = []
for k in range(1, $ITERS + 1):
    p = "results/metrics_${P}dev%d.json" % k
    if os.path.exists(p): m = json.load(open(p))["qt4-1"]; c.append((m["S"], m["Rbar"], k))
print(max(c)[2] if c else 0)
PY
)
log "$P best iteration by dev: $best"
if [ "$best" != "0" ]; then
  killv; scripts/serve_lora.sh $SFT sft policy $H/ckpt/${P}i$best 8001 0.85 && {
    scripts/specs/run_eval_splits.sh ps2${ARM}${RSEED} policy 8001
    uv run python scripts/metrics.py ps2${ARM}${RSEED} policy >> $L 2>&1; }
fi
killv; log "AB $P DONE"; echo DONE > ~/logs/${P}.done
