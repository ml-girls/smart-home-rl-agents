#!/bin/bash
# Queue (after Stage 1): zero-shot base benchmark -> controlled reward comparison arms A (bin), B (eq1), C (timing-aware v2) from the same SFT checkpoint,
# first replicate (RSEED=1) then second replicate (RSEED=2). Each arm script benchmarks its best-dev iteration on QT4-1/2/3. Stage 3 runs afterwards if time allows.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log
log() { echo "[$(date +%T)] $*" >> $L; }
killv() { pkill -f "[b]in/vllm serve"; sleep 10; }
while [ ! -f ~/logs/pscreen_stage1.done ]; do sleep 120; done
if [ ! -f ~/logs/pbase.done ]; then
  log "base zero-shot benchmark (same vLLM / chat template / ReAct harness) start"
  killv
  scripts/serve_lora.sh Qwen/Qwen3-4B base policy - 8001 0.85 && {
    scripts/specs/run_eval_splits.sh pbase base 8001
    uv run python scripts/metrics.py pbase base >> $L 2>&1; touch ~/logs/pbase.done; }
fi
[ -f ~/logs/move_T0.txt ] && export T0_OVERRIDE="$(cat ~/logs/move_T0.txt)"
log "A/B/C trainer recipe: ${T0_OVERRIDE:-default (lr 2e-5, 1 epoch, ACC 8)}"
for rseed in 1 2; do
  for arm in A B C; do
    [ -f ~/logs/s2${arm}${rseed}.done ] && continue
    log "QUEUE: ARM=$arm RSEED=$rseed"
    ARM=$arm RSEED=$rseed scripts/chains/stage2_ab.sh
  done
done
killv; log "QUEUE A/B/C DONE"; echo DONE > ~/logs/queue_ab.done
