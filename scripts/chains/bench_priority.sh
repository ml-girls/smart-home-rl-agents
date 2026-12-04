#!/bin/bash
# Run the SFT QT4-1/2/3 benchmark (50 episodes per split) right after R9 finishes, then resume the Stage-1 chain (R10 onward).
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome; L=~/logs/pscreen.log
SFT=$H/ckpt/sft4b_paper_merged
while [ ! -f ~/logs/pscr_r9_turncred.done ]; do sleep 3; done
pkill -f "bin/bash scripts/chains/[p]screen_chain"; sleep 1
pkill -f "[g]rpo_train2.py"; pkill -f "[b]uild_rl_recipe.py"; pkill -f "[b]in/vllm serve"; sleep 15
log() { echo "[$(date +%T)] $*" >> $L; }
log "SFT benchmark (priority run) start; Stage-1 chain paused before R10"
scripts/serve_lora.sh $SFT sft policy - 8001 0.85 || { log "SFT benchmark: serve failed"; }
scripts/specs/run_eval_splits.sh psft4t sft 8001
uv run python scripts/metrics.py psft4t sft >> $L 2>&1
touch ~/logs/sftbench.done
pkill -f "[b]in/vllm serve"; sleep 10
log "SFT benchmark done; resuming Stage-1 chain"
nohup scripts/chains/pscreen_chain.sh > ~/logs/pscreen_chain2.out 2>&1 < /dev/null &
