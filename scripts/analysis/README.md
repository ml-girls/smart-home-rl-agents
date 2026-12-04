# scripts/analysis

Offline analyses. They read the committed per-episode results (`results/episodes/`), benchmark episodes (`data/benchmark/`) and metrics JSONs, and write into `results/analysis/` (or `results/`). None of them needs a GPU. Scripts that import the simulator code (`stage3_*`, `reward_offline.py score`, `loophole_advantage.py`, `failure_taxonomy.py`) need the SimuHome Python environment; the plotting scripts need matplotlib.

| Script | Produces |
|---|---|
| `analyze_all.sh` | Reruns the timing audit, failure breakdown, paired tests and both benchmark figures on every benchmark run (`--no-sync` skips pulling from the `preetika` branch) |
| `failure_taxonomy.py` | One failure category per episode, plus the anchor-read flag on QT4-2 (`bench_failures_*`) |
| `paired_stats.py` | Exact McNemar test and bootstrap CI between two runs on the same episodes |
| `plot_timing.py` | Timing-error histogram, failure-breakdown figure and the worked-example figure |
| `plot_ablation.py` | Reward-ablation figure: mean GRPO advantage per behaviour on the shared Stage 3 pool, and QT4-2 test outcomes per trained reward, from `stage3_mechanism.csv` and `stage3_episodes.csv` |
| `plot_stage3.py` | Stage 3 timing figure: signed start error per goal and behaviour counts per model (optionally only the listed runs), from `stage3_episodes.csv` |
| `plot_training.py` | Stage 2 training-curves figure (loss, KL, dev success) from the training logs |
| `stage3_bench.py` | Stage 3 per-episode table (`stage3_episodes.csv`, read by `plot_stage3.py`), paired tests, tolerance sweep and the read / reasoned / on-time funnel (`stage3_summary.txt`) |
| `stage3_mechanism.py` | GRPO advantage each reward gives each behaviour on the Stage 3 pool (`stage3_mechanism.{txt,csv}`) |
| `reward_offline.py` | Outcome-only vs partial-credit vs timing-aware rewards on the benchmark episodes (`reward_offline_*`) |
| `loophole_advantage.py` | Advantage a loophole success would get under each reward (`loophole_advantage.md`) |
| `tolerance_sweep.py` | Strict success at several timing tolerances |
| `leak_audit.py` | Overlap check between SFT, RL, dev and benchmark episodes (`results/leak_audit*.txt`) |
| `validate_qt41.py`, `make_seed_lists.py`, `subset_eval.py` | Ambiguous-timing check for QT4-1 episodes and the validated seed lists / subset scores built from it |
| `summarize_stage.py`, `wrong_time_examples.py` | Wrote `results/RESULTS.md` and `results/wrong_time_examples.md` on the training machine (they read its `experiments/` folder) |
