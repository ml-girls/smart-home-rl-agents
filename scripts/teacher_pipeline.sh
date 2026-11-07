#!/bin/zsh
# Teacher (Fireworks, 6 shards, hint on) on v2 clean practice tasks 2001-2349 -> SFT v2 data.
# Seeds 2350-2400 are held out for the toy GRPO eval. Resumable: re-run to skip finished seeds.
set -u
P="${PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"  # dir holding SimuHome-main/, sft/, this repo
EP="data/train/train_qt4-1_feasible_v2_clean/episodes"
log() { echo "=== $1 $(date)"; }
log "teacher start"
SIMUHOME_EMBED=ollama SIMUHOME_TEACHER_HINT=1 SIMUHOME_ERROR_DETAIL=1 \
  "$P/smart-home-rl-agents/scripts/run_sharded.sh" "$P/SimuHome-main/eval_spec.teacher_v2.yaml" 2001 2349 6
log "teacher exit $?"
cd "$P/SimuHome-main"
uv run python "$P/smart-home-rl-agents/scripts/build_sft_data.py" \
  --runs experiments/teacher_v2_deepseek_qt4-1_feasible_shard* --episodes "$EP" --out "$P/sft/v2/all.jsonl"
"$P/sft/.venv/bin/python" "$P/smart-home-rl-agents/scripts/prep_sft.py" "$P/sft/v2/all.jsonl" "$P/sft/v2/data" --max-tokens 7168
echo "$P/SimuHome-main/$EP" > "$P/sft/v2/EPISODES_DIR"
[ -s "$P/sft/v2/data/train.jsonl" ] && [ -s "$P/sft/v2/data/valid.jsonl" ] && touch "$P/sft/v2/READY" && log "SFT v2 data READY"
