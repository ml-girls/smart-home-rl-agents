#!/bin/bash
# Stage 1 screening on QT4-1 only. Teacher-trace SFT (data/sft_v2.jsonl, no oracle) -> shared rollout pool -> 12 one-factor GRPO variants -> dev eval each.
# Resumable: finished recipes leave ~/logs/pscr_<name>.done. Results: ~/logs/pscreen.log, results/metrics_pscr_*.json
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log; PY=~/vllm-env/.venv/bin/python
SFT=$H/ckpt/sft4b_paper_merged; Q4=Qwen/Qwen3-4B
POOL_SEEDS=$(seq -s, 2301 2332); DEV_LO=3001; DEV_N=80
T0="LR=2e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=1 ACC=8 MAX_SEQ=120 LOSS_NORM=tokens"
log() { echo "[$(date +%T)] $*" >> $L; }
killv() { pkill -f "[b]in/vllm serve"; sleep 10; }

rollouts() {  # tag model temp seedbase : 8 samples per episode on the shared pool episodes
  for j in 1 2 3 4 5 6 7 8; do
    SEEDS=$POOL_SEEDS QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh $1_j$j react feasible 0 0 data/train2 $2 $3 $(( $4 + j )) 50 1 &
    sleep 4
  done; wait
}
devrun() {  # tag model : greedy dev eval, 4 shards
  for s in 0 1 2 3; do
    lo=$(( DEV_LO + s*DEV_N/4 )); sd=$(seq -s, $lo $(( lo + DEV_N/4 - 1 )))
    SEEDS=$sd QT=qt4-1 PORT=8001 scripts/specs/run_policy.sh $1_qt4-1_s$((s+1)) react feasible 0 0 data/dev $2 0.0 - 50 0 &
    sleep 6
  done; wait
  log "DEV $1: $(NEXP=$DEV_N uv run python scripts/metrics.py $1 $2 qt4-1 --epdir data/dev 2>&1 | head -1 | cut -c1-220)"
}
recipe() {  # name pool pool_model train_base base_name builder_env trainer_env
  name=$1; pool=$2; pm=$3; tb=$4; bn=$5
  [ -f ~/logs/pscr_$name.done ] && return
  killv
  env $6 uv run python scripts/build_rl_recipe.py data/pscr_$name.jsonl $pool $pm data/train2 >> $L 2>&1
  env $T0 $7 LOG=results/pscr_train_log.jsonl $PY scripts/grpo_train2.py data/pscr_$name.jsonl ckpt/pscr_$name $tb - > ~/logs/pscr_${name}_train.log 2>&1
  [ -f ckpt/pscr_$name/adapter_config.json ] || { log "TRAIN FAILED $name"; return; }
  log "trained $name: $(tail -2 ~/logs/pscr_${name}_train.log | head -1 | cut -c1-160)"
  scripts/serve_lora.sh $tb $bn policy $H/ckpt/pscr_$name 8001 0.85 || { log "SERVE FAILED $name"; return; }
  devrun pscr_${name}_dev policy; touch ~/logs/pscr_$name.done
}

while ! grep -q "^saved" ~/logs/sft4b_paper_train.log 2>/dev/null; do sleep 60; done
log "SFT (paper recipe: lr 5e-5, bs 1, 3 ep; sft_v2) finished"

# 1) SFT policy: dev eval + shared rollout pools (T=1.0 and T=1.2 for the exploration recipe)
if [ ! -f ~/logs/pscr_pools.done ]; then
  killv; scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || exit 1
  devrun pscr_sft_dev sft
  log "ppool0 rollouts (SFT, T=1.0)"; rollouts ppool0 sft 1.0 100
  log "ppool1 rollouts (SFT, T=1.2)"; rollouts ppool1 sft 1.2 200
  killv; scripts/serve_lora.sh $Q4 base policy - 8001 0.85 || exit 1
  devrun pscr_basemodel_dev base
  log "ppoolb rollouts (base Qwen3-4B, T=1.0)"; rollouts ppoolb base 1.0 300
  touch ~/logs/pscr_pools.done
fi

# 2) one-factor ablations vs r0 (all on ppool0 unless noted)
B0="REWARD=bin ADV=grpo KAPPA=0 SELECT=random POS_BOOST=0"
recipe r0_base      ppool0 sft  $SFT sft  "$B0" ""
recipe r1_reward    ppool0 sft  $SFT sft  "$B0 REWARD=eq1" ""
recipe r2_drgrpo    ppool0 sft  $SFT sft  "$B0 ADV=dr" "LOSS_NORM=const NORM_C=1000"
recipe r3a_kl0      ppool0 sft  $SFT sft  "$B0" "BETA=0"
recipe r3b_kl01     ppool0 sft  $SFT sft  "$B0" "BETA=0.1"
recipe r4_cliphigh  ppool0 sft  $SFT sft  "$B0" "CLIP_HI=0.28"
recipe r5_dynsamp   ppool0 sft  $SFT sft  "$B0 SELECT=informative" ""
recipe r6_curric    ppool0 sft  $SFT sft  "$B0 SELECT=hard" ""
recipe r7_explore   ppool1 sft  $SFT sft  "$B0" "ENT_COEF=0.005"
recipe r8_posboost  ppool0 sft  $SFT sft  "$B0 POS_BOOST=0.5" ""
recipe r9_turncred  ppool0 sft  $SFT sft  "$B0 KAPPA=0.5" ""
recipe r10_baseinit ppoolb base $Q4  base "REWARD=eq1 ADV=grpo KAPPA=0 SELECT=informative" ""

# 3) SFT benchmark (QT4-1 + zero-shot QT4-2/3) for the final table
if [ ! -f ~/logs/sftbench.done ]; then
  killv; scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || exit 1
  scripts/specs/run_eval_splits.sh psft4t sft 8001
  uv run python scripts/metrics.py psft4t sft >> $L 2>&1; touch ~/logs/sftbench.done
fi
killv; log "STAGE1 DONE"; echo DONE > ~/logs/pscreen_stage1.done
