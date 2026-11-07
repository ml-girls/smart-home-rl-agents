#!/bin/zsh
# Mac GPU queue (one GPU job at a time). Baselines use the fixed harness (doc tool via
# local embeddings, Qwen json_object mode). SFT v2 runs as soon as its data is ready
# (flag file written by teacher_pipeline.sh), alone on the GPU.
set -u
P="${PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"  # dir holding SimuHome-main/, sft/, this repo
PY="$P/sft/.venv/bin/python"
export SIMUHOME_EMBED=ollama
log() { echo "=== $1 $(date)"; }

sft_if_ready() {
  [ -f "$P/sft/v2/READY" ] && [ ! -f "$P/sft/v2/SFT_DONE" ] || return 0
  log "SFT v2 start"
  ollama ps | awk 'NR>1{print $1}' | xargs -n1 ollama stop 2>/dev/null; sleep 10
  "$PY" -m mlx_lm lora --model mlx-community/Qwen3-4B-Instruct-2507-4bit --train \
    --data "$P/sft/v2/data" --adapter-path "$P/sft/v2/adapters_qwen3-4b" \
    --mask-prompt --batch-size 1 --num-layers 16 --iters 200 --learning-rate 1e-5 \
    --max-seq-length 7168 --grad-checkpoint --steps-per-report 5 --steps-per-eval 25 \
    --val-batches 10 --save-every 50 > "$P/sft/v2/sft_train.log" 2>&1
  RC=$?; log "SFT v2 exit $RC"; [ $RC -eq 0 ] && touch "$P/sft/v2/SFT_DONE"
}

baseline() {
  log "baseline $1 start"
  (cd "$P/SimuHome-main" && uv run simuhome eval-start --spec "eval_spec.$1.yaml" 2>&1 | tail -3)
  log "baseline $1 done"
  sft_if_ready
}

baseline baseline_v2_llama_docfix_qt4-1_feasible
baseline baseline_v2_llama_docfix_qt4-2_feasible
baseline baseline_v2_qwen_qt4-1_feasible
baseline baseline_v2_qwen_qt4-2_feasible
baseline baseline_v2_qt4-3_feasible

log "waiting for SFT v2 data"
while [ ! -f "$P/sft/v2/READY" ]; do sleep 60; done
sft_if_ready

log "GRPO start"
"$PY" "$P/smart-home-rl-agents/rl/toy_grpo.py" --episodes "$(cat "$P/sft/v2/EPISODES_DIR")" \
  --out "$P/sft/v2/grpo_toy_qwen3-4b" --steps 60 --prompts-per-step 2 --group 6 \
  > "$P/sft/v2/grpo_toy.log" 2>&1
log "GRPO exit $?"
log "all done"
