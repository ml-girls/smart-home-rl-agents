#!/bin/bash
# Every 15 min: regenerate results/RESULTS.md and push whatever changed to backup/preetika; one final push after Stage 3 finishes.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH
FILES="results/RESULTS.md results/wrong_time_examples.md results/pscreen.log results/valid_subset.json results/valid_*.txt results/leak_audit.txt results/metrics_pscr_*.json results/metrics_ps2*.json results/metrics_s2*.json results/metrics_s3*.json results/metrics_psft4t.json results/metrics_pbase.json results/rl_recipe_stats.jsonl results/pscr_train_log.jsonl results/s2*_train_log.jsonl results/s3_train_log.jsonl scripts/chains/queue_ab.sh scripts/chains/stage2_ab.sh scripts/reward_v2.py scripts/chains/bench_priority.sh scripts/analysis/summarize_stage.py scripts/analysis/wrong_time_examples.py scripts/analysis/subset_eval.py scripts/chains/publish_watch.sh scripts/grpo_train2.py scripts/build_rl_recipe.py"
while true; do
  final=0; [ -f ~/logs/stage3.done ] && final=1
  uv run python scripts/analysis/subset_eval.py >> ~/logs/publish.log 2>&1
  uv run python scripts/analysis/wrong_time_examples.py >> ~/logs/publish.log 2>&1
  uv run python scripts/analysis/summarize_stage.py >> ~/logs/publish.log 2>&1
  cp ~/logs/pscreen.log results/pscreen.log 2>/dev/null
  for f in $FILES; do [ -e "$f" ] && git add "$f"; done
  if ! git diff --cached --quiet; then
    git commit -q -m "Update results (auto)" && GIT_TERMINAL_PROMPT=0 git push backup preetika >> ~/logs/publish.log 2>&1
  fi
  [ $final = 1 ] && break
  sleep 900
done
echo DONE > ~/logs/publish.done
