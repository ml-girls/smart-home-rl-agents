#!/bin/bash
# Every 15 min: regenerate results/RESULTS.md and push whatever changed to backup/preetika; one final push after Stage 3 finishes.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH
FILES="results/RESULTS.md results/pscreen.log results/stage2_recipe.txt results/valid_subset.json results/valid_*.txt results/metrics_pscr_*.json results/metrics_s2dev*.json results/metrics_s3*.json results/metrics_psft4t.json results/metrics_psrl.json results/rl_recipe_stats.jsonl results/pscr_train_log.jsonl results/s2_train_log.jsonl results/s3_train_log.jsonl scripts/stage2_chain.sh scripts/stage3_chain.sh scripts/pick_recipe.py scripts/summarize_stage.py scripts/subset_eval.py scripts/make_seed_lists.py scripts/publish_watch.sh"
while true; do
  final=0; [ -f ~/logs/stage3.done ] && final=1
  uv run python scripts/subset_eval.py >> ~/logs/publish.log 2>&1
  uv run python scripts/summarize_stage.py >> ~/logs/publish.log 2>&1
  cp ~/logs/pscreen.log results/pscreen.log 2>/dev/null; cp ~/logs/stage2_recipe.txt results/ 2>/dev/null
  for f in $FILES; do [ -e "$f" ] && git add "$f"; done
  if ! git diff --cached --quiet; then
    git commit -q -m "Update results (auto)" && GIT_TERMINAL_PROMPT=0 git push backup preetika >> ~/logs/publish.log 2>&1
  fi
  [ $final = 1 ] && break
  sleep 900
done
echo DONE > ~/logs/publish.done
