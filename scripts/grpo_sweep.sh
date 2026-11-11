#!/bin/zsh
# Overnight 2026-11-10: toy GRPO sweep. run3 = faster lr with KL; run4 = run2 lr without KL (KL ablation).
set -u
P="${P:-$(cd "$(dirname "$0")/../.." && pwd)}"  # project root (repo checked out inside it)
PY="$P/sft/.venv/bin/python"
EP="$(cat "$P/sft/v2/EPISODES_DIR")"
log() { echo "=== $1 $(date)"; }
run() { n=$1; shift
  log "GRPO $n start"
  "$PY" "$P/smart-home-rl-agents/rl/toy_grpo.py" --episodes "$EP" --out "$P/sft/v2/grpo_toy${n}_qwen3-4b" \
    --prompts-per-step 2 --group 6 "$@" > "$P/sft/v2/grpo_toy${n}.log" 2>&1
  log "GRPO $n exit $?"; }
ollama ps | awk 'NR>1{print $1}' | xargs -n1 ollama stop 2>/dev/null
run 3 --steps 100 --lr 5e-6 --beta 0.04 --eval-every 25
run 4 --steps 60 --lr 2e-6 --beta 0.0 --eval-every 20
log "all done"
