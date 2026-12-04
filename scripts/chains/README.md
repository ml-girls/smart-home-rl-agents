# scripts/chains

Shell chains that ran Stage 1 and Stage 2 end to end (rollouts, GRPO data, training, serving, dev evaluation, benchmark) on the original single-GPU machine. They hard-code that machine's layout (`~/SimuHome`, `~/vllm-env`, `~/logs`, `ckpt/`) and are kept so that every reported Stage 1 and Stage 2 number can be traced to the exact commands that produced it. Stage 3 was run with `scripts/babel/` and `scripts/kaggle/` instead.

| Script | What it ran |
|---|---|
| `pscreen_chain.sh` | Stage 1: shared rollout pool, recipes R0-R10, dev evaluation, SFT benchmark |
| `pilot_move.sh` | R11 pilot of the stronger trainer recipe, then starts `queue_ab.sh` |
| `queue_ab.sh` | Zero-shot base benchmark, then the on-policy reward runs in order |
| `stage2_ab.sh` | One on-policy GRPO run with a given reward (`ARM=A` outcome-only, `B` partial credit, `C` timing-aware; `RSEED`); only `A` was run and became Stage 2 |
| `stage2_chain.sh`, `pick_recipe.py` | Earlier Stage 2 driver that picked its recipe from Stage 1 results (superseded by `stage2_ab.sh`) |
| `bench_priority.sh` | One-off: ran the SFT benchmark between Stage 1 recipes |
| `publish_watch.sh` | One-off: periodically regenerated `results/RESULTS.md` and pushed results |
