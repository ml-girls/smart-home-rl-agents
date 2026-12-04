# Reproduce the final report

Every table and figure in the final report, the script that produces it and where its output lands. Run all commands from the repository root. The analyses need only committed files and the SimuHome Python environment (`uv sync --locked`); training and evaluation need a GPU, vLLM and the LoRA adapters from the GitHub release `outputs-2026-11-18` (see [method.md](method.md)).

| Report item | Script | Output |
|---|---|---|
| Table 1, main benchmark (S, St, mean reward, McNemar) | `scripts/metrics.py`, `scripts/analysis/analyze_all.sh` | `results/metrics_*.json`, `results/analysis/bench_timing_*` |
| Figure 1a, worked loophole example | `scripts/analysis/plot_timing.py example` | `results/analysis/example_sft_seed48.png` |
| Figure 1b, signed timing error on QT4-2 | `scripts/analysis/analyze_all.sh` (`plot_timing.py hist`) | `results/analysis/hist_bench_qt4-2.png` |
| Figure 2, Stage 2 training curves | `scripts/analysis/plot_training.py OUT.pdf` | figure file given as argument |
| Figure 3, Stage 3 timing and behaviour on QT4-2 | `scripts/analysis/stage3_bench.py`, then `scripts/analysis/plot_stage3.py OUT.pdf` | `results/analysis/stage3_episodes.csv`, `stage3_summary.txt`, figure file |
| Table 2, what each reward reinforces | `scripts/analysis/stage3_mechanism.py` | `results/analysis/stage3_mechanism.{txt,csv}` |
| Appendix, dev results (Stages 1 and 2) | `scripts/metrics.py` per run, tabulated by `scripts/analysis/summarize_stage.py` | `results/metrics_pscr_*_dev.json`, `results/metrics_s2A1dev*.json`, `results/RESULTS.md` |
| Appendix, failure breakdown figure | `scripts/analysis/analyze_all.sh` (`failure_taxonomy.py`) | `results/analysis/failures_bench.png`, `bench_failures_*` |
| Appendix, mean reward per outcome | `scripts/analysis/reward_offline.py` | `results/analysis/reward_offline_*` |
| Appendix, strict-success tolerance sweep | `scripts/analysis/tolerance_sweep.py` | printed table |
| Loophole advantage per reward (offline check before Stage 3) | `scripts/analysis/loophole_advantage.py` | `results/analysis/loophole_advantage.md` |
| Leakage audit | `scripts/analysis/leak_audit.py` | `results/leak_audit*.txt` |
