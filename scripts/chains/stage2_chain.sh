#!/bin/bash
# Stage 2: on-policy GRPO with the recipe picked from Stage 1, starting from the paper-recipe SFT; dev eval per iteration, then the QT4-1/2/3 benchmark of the best iteration.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log; PY=~/vllm-env/.venv/bin/python
SFT=$H/ckpt/sft4b_paper_merged; DEV_LO=3001; DEV_N=80; ITERS=${ITERS:-3}; N=32
T0="LR=2e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=1 ACC=8 MAX_SEQ=120 LOSS_NORM=tokens"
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

while [ ! -f ~/logs/pscreen_stage1.done ]; do sleep 120; done
eval "$($PY scripts/chains/pick_recipe.py)"
log "STAGE2 start: recipe=$NAMES builder='$BENV' trainer='$TENV' temp=$TEMP"

prev=-
for it in $(seq 1 $((ITERS+1))); do
  killv
  if [ "$prev" = "-" ]; then scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || break; name=sft
  else scripts/serve_lora.sh $SFT sft policy $H/$prev 8001 0.85 || break; name=policy; fi
  [ "$prev" != "-" ] && devrun s2dev$((it-1)) $name
  [ $it -gt $ITERS ] && break
  tag=s2i$it; lo=$(( 2401 + (it-1)*N )); seeds=$(seq -s, $lo $((lo+N-1)))
  log "s2 it$it rollouts (model=$name seeds $lo..$((lo+N-1)))"
  for j in 1 2 3 4 5 6 7 8; do
    SEEDS=$seeds QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh ${tag}_j$j react feasible 0 0 data/train2 $name $TEMP $((it*1000+j)) 50 1 &
    sleep 4
  done; wait
  env $BENV uv run python scripts/build_rl_recipe.py data/$tag.jsonl ${tag}_j $name data/train2 >> $L 2>&1
  killv
  [ -s data/$tag.jsonl ] || { log "s2 it$it: no usable groups"; break; }
  env $T0 $TENV LOG=results/s2_train_log.jsonl $PY scripts/grpo_train2.py data/$tag.jsonl ckpt/$tag $SFT $( [ "$prev" = "-" ] && echo - || echo $H/$prev ) > ~/logs/${tag}_train.log 2>&1
  [ -f ckpt/$tag/adapter_config.json ] || { log "s2 it$it TRAIN FAILED"; break; }
  log "s2 it$it trained"; prev=ckpt/$tag
done

# best iteration by dev (S, Rbar) among iterations 1..ITERS; fall back to the last trained one
best=$($PY - <<PY
import json, os
c = []
for k in range(1, $ITERS + 1):
    p = "results/metrics_s2dev%d.json" % k
    if os.path.exists(p): m = json.load(open(p))["qt4-1"]; c.append((m["S"], m["Rbar"], k))
print(max(c)[2] if c else 0)
PY
)
log "STAGE2 best iteration by dev: $best"
if [ "$best" != "0" ]; then
  killv; scripts/serve_lora.sh $SFT sft policy $H/ckpt/s2i$best 8001 0.85 && {
    scripts/specs/run_eval_splits.sh psrl policy 8001
    uv run python scripts/metrics.py psrl policy >> $L 2>&1; }
fi
killv; log "STAGE2 DONE"; echo DONE > ~/logs/stage2.done
