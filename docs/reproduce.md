# Reproduce the final report

Every table and figure in the final report, the script that produces it and where its output lands. Run all commands from the repository root, with the SimuHome Python environment (`uv sync --locked`, then `uv run python ...`); plotting scripts also need matplotlib. Rows marked *training machine* read files that were never committed (raw `experiments/` run folders, or the `data/train2` and `data/dev` episodes), so they cannot be rerun from a clone; their committed outputs are the record. Training and evaluation need a GPU, vLLM and the LoRA adapters from the GitHub release `outputs-2026-11-18` (see [method.md](method.md)).

**Do not run `scripts/metrics.py` on a clone.** It scores the raw `experiments/` folder of a fresh evaluation run; on a clone that folder is empty and the script would overwrite `results/metrics_<tag>.json` with zero successes.

| Report item | Script | Output |
|---|---|---|
| Table 1, main benchmark (S, St, mean reward, McNemar) | `scripts/metrics.py` (*training machine*), then `scripts/analysis/analyze_all.sh` | `results/metrics_*.json`, `results/analysis/bench_timing_*` |
| Figure 1a, worked loophole example | `scripts/analysis/plot_timing.py example results/episodes/psft4t_qt4-2_s4/sft/qt4-2_feasible_seed_48.json data/benchmark/qt4-2_feasible_seed_48.json OUT.png --event "dishwasher finishes" --event-offset-min 27` | `results/analysis/example_sft_seed48.png` |
| Figure 1b, signed timing error on QT4-2 | `scripts/analysis/analyze_all.sh` (`plot_timing.py hist`) | `results/analysis/hist_bench_qt4-2.png` |
| Figure 2, training curves of on-policy outcome-only GRPO (Stage 2) | `scripts/analysis/plot_training.py OUT.pdf` | figure file given as argument |
| Figure 3, reward ablations (advantage per behaviour on the shared pool; QT4-2 test outcomes) | `scripts/analysis/stage3_mechanism.py` and `scripts/analysis/stage3_bench.py`, then `scripts/analysis/plot_ablation.py OUT.pdf` | figure file given as argument |
| Figure 4, reward-ablation timing and behaviour on QT4-2 | `scripts/analysis/stage3_bench.py`, then `scripts/analysis/plot_stage3.py OUT.pdf sft b3A b3C` | `results/analysis/stage3_episodes.csv`, `stage3_summary.txt`, figure file |
| Table 2, improvements over the baselines | `scripts/analysis/stage3_bench.py` and `scripts/analysis/paired_stats.py` | `results/analysis/stage3_summary.txt` |
| Appendix, what each reward reinforces (incl. early-gated) | `scripts/analysis/stage3_mechanism.py` | `results/analysis/stage3_mechanism.{txt,csv}` |
| Appendix, dev results (Stages 1 and 2) | `scripts/metrics.py` per run, tabulated by `scripts/analysis/summarize_stage.py` (both *training machine*) | `results/metrics_pscr_*_dev.json`, `results/metrics_s2A1dev*.json`, `results/RESULTS.md` |
| Appendix, failure breakdown figure | `scripts/analysis/analyze_all.sh` (`failure_taxonomy.py`) | `results/analysis/failures_bench.png`, `bench_failures_*` |
| Appendix, strict-success tolerance sweep | `scripts/analysis/tolerance_sweep.py` | printed table |
| Loophole advantage per reward (offline check before Stage 3) | `scripts/analysis/loophole_advantage.py "results/episodes/psft4t_qt4-2_*/*" "results/episodes/ps2A1_qt4-2_*/*"` | `results/analysis/loophole_advantage.md` |
| Leakage audit | `scripts/analysis/leak_audit.py` (*training machine*) | `results/leak_audit*.txt` |
