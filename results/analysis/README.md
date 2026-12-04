# results/analysis

Outputs of the scripts in `scripts/analysis/`; start with [FINDINGS.md](FINDINGS.md), which explains every number and figure here.

| Files | Produced by |
|---|---|
| `bench_timing_{episodes.csv,summary.md}`, `hist_bench_qt4-2.png` | `timing_audit.py` and `plot_timing.py hist`, via `analyze_all.sh` |
| `bench_failures_{episodes.csv,summary.md}`, `failures_bench.png` | `failure_taxonomy.py` and `plot_timing.py failures`, via `analyze_all.sh` |
| `example_sft_seed48.png` | `plot_timing.py example` |
| `stage3_summary.txt`, `stage3_episodes.csv` | `stage3_bench.py` (the `.txt` is its printed output) |
| `stage3_mechanism.{txt,csv}`, `stage3_mechanism_kaggle.{txt,csv}` | `stage3_mechanism.py` on the Babel pool (default) and the Kaggle pool |
| `reward_offline_{episodes.csv,summary.md}` | `reward_offline.py` |
| `loophole_advantage.md` | `loophole_advantage.py` |
| `dev_success.csv` | per-episode dev success (label, seed, S) behind the dev significance tests in FINDINGS.md section 2, in the format `paired_stats.py` reads; no script in the repo writes it |
