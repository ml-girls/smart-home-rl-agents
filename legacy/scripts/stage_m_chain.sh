#!/bin/bash
# Matched reward comparison: GRPO with an outcome-only reward vs a partial-credit reward. Both arms start from the same SFT checkpoint with the same seeded LoRA init,
# use the same training episodes, rollout counts, sampling seeds, number of training sequences/steps and hyper-parameters per iteration; ONLY the reward differs.
# Final iteration (no checkpoint selection) of each arm is benchmarked on QT4-1/2/3 with strict timing success. Runs after Stage 1.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log; PY=~/vllm-env/.venv/bin/python
SFT=$H/ckpt/sft4b_paper_merged; ITERS=${ITERS:-3}; N=24
TRAIN_SEEDS=($(tr ',' ' ' < results/valid_train_s3.txt)); DEV_FILE=results/valid_dev_seeds.txt
BASEB="ADV=grpo KAPPA=0 SELECT=random POS_BOOST=0 MAX_RECORDS=120"
TENV="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.28 EPOCHS=1 ACC=8 MAX_SEQ=120 LOSS_NORM=tokens SEED=0"
declare -A REW=([out]=bin [par]=eq1); declare -A PREV=([out]=-  [par]=-)
log() { echo "[$(date +%T)] $*" >> $L; }
killv() { pkill -f "[b]in/vllm serve"; sleep 10; }
devrun() {  # tag model : greedy dev eval on the validated dev episodes (stride 50), 4 shards
  seeds=($(tr ',' ' ' < $DEV_FILE)); n=${#seeds[@]}; per=$(( (n+3)/4 ))
  for s in 0 1 2 3; do
    chunk=$(printf "%s," "${seeds[@]:$((s*per)):$per}"); chunk=${chunk%,}; [ -z "$chunk" ] && continue
    SEEDS=$chunk QT=qt4-1 PORT=8001 specs/run_policy.sh $1_qt4-1_s$((s+1)) react feasible 0 0 data/dev $2 0.0 - 50 0 &
    sleep 6
  done; wait
  log "DEV(valid) $1: $(NEXP=$n uv run python scripts/metrics.py $1 $2 qt4-1 --epdir data/dev 2>&1 | head -1 | cut -c1-220)"
}

while [ ! -f ~/logs/pscreen_stage1.done ]; do sleep 120; done
log "STAGE-M (matched outcome-only vs partial-credit) start: iters=$ITERS episodes/iter=$N G=8 builder='$BASEB' trainer='$TENV'"

for it in $(seq 1 $((ITERS+1))); do
  for arm in out par; do
    killv; prev=${PREV[$arm]}
    if [ "$prev" = "-" ]; then scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || continue; name=sft
    else scripts/serve_lora.sh $SFT sft policy $H/$prev 8001 0.85 || continue; name=policy; fi
    [ "$prev" = "-" ] && [ ! -f ~/logs/s3sft.done ] && { devrun s3sft_dev sft; touch ~/logs/s3sft.done; }
    [ "$prev" != "-" ] && devrun m_${arm}_dev$((it-1)) $name
    if [ $it -gt $ITERS ]; then
      specs/run_eval_splits.sh m_${arm}_bench policy 8001
      uv run python scripts/metrics.py m_${arm}_bench policy >> $L 2>&1
      continue
    fi
    tag=m_${arm}_i$it; off=$(( (it-1)*N )); seeds=$(printf "%s," "${TRAIN_SEEDS[@]:$off:$N}"); seeds=${seeds%,}
    log "m/$arm it$it rollouts (model=$name, same $N validated episodes for both arms)"
    for j in 1 2 3 4 5 6 7 8; do
      SEEDS=$seeds QT=qt4-1 PORT=8001 specs/run_policy.sh ${tag}_j$j react feasible 0 0 data/train2 $name 1.0 $((it*1000+j)) 50 1 &
      sleep 4
    done; wait
    env REWARD=${REW[$arm]} $BASEB uv run python scripts/build_rl_recipe.py data/$tag.jsonl ${tag}_j $name data/train2 >> $L 2>&1
    killv
    [ -s data/$tag.jsonl ] || { log "m/$arm it$it: no usable groups"; continue; }
    env $TENV LOG=results/m_train_log.jsonl $PY scripts/grpo_train2.py data/$tag.jsonl ckpt/$tag $SFT $( [ "$prev" = "-" ] && echo - || echo $H/$prev ) > ~/logs/${tag}_train.log 2>&1
    [ -f ckpt/$tag/adapter_config.json ] || { log "m/$arm it$it TRAIN FAILED"; continue; }
    log "m/$arm it$it trained"; PREV[$arm]=ckpt/$tag
  done
done
killv; log "STAGE-M DONE"; echo DONE > ~/logs/stagem.done
