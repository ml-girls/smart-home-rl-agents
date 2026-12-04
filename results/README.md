# results

Outputs of every run that the report uses. Paths here are read by the analysis scripts and written by the cluster jobs, so files are not renamed or moved.

- `metrics_<tag>.json`: success, strict success and mean reward per split for one run, written by `scripts/metrics.py`. Tags: `pbase` (zero-shot), `psft4t` (SFT), `pscr_*_dev` (Stage 1 recipes on dev), `s2A1dev{1,2,3}` (Stage 2 dev per iteration), `ps2A1` / `armA_babel_{1,3}` (Stage 2 benchmark), `pb3A` / `pb3C` / `pb3D` (Stage 3 outcome-only / timing-aware / early-gated models).
- `episodes/`: per-episode results (score, tool calls, raw model responses) for the runs above and the Stage 3 rollout pools (`b3poolq2_*` on Babel, `s3poolq2_*` on Kaggle). Every analysis reads from here.
- `datasets/`: SFT records (`sft_v2.jsonl`) and the GRPO training records of every Stage 1 recipe and Stage 2 iteration.
- `logs/`, `*_train_log.jsonl`, `pscreen.log`, `rl_recipe_stats.jsonl`: training logs (loss, KL, clip fraction per step) and pipeline logs.
- `RESULTS.md`, `wrong_time_examples.md`: tables generated on the training machine by `scripts/analysis/summarize_stage.py` and `wrong_time_examples.py`.
- `leak_audit*.txt`, `valid_*`: leakage audit output and the validated (unambiguous-timing) seed lists.
- [`analysis/`](analysis/): outputs of `scripts/analysis/` and the written findings behind every number in the report.
