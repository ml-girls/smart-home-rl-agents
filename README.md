# Smart-home RL agents: GRPO + LoRA on SimuHome (10-617 course project)

Small (4B) language-model agents score near 0% on the workflow-scheduling queries of the SimuHome smart-home benchmark. We fine-tune Qwen3-4B with LoRA in three steps (zero-shot, then SFT on verified teacher traces, then GRPO with simulator rewards) and ask whether RL helps beyond SFT and whether the reward design matters. Training uses QT4-1 (time-based scheduling); QT4-2 (event-triggered) and QT4-3 (coordinated) test transfer. Stage 1 screens 11 one-factor GRPO recipes (plus one pilot) on dev, Stage 2 runs on-policy GRPO with an outcome-only reward (1 for success, 0 otherwise), and Stage 3 compares three rewards on QT4-2 with everything else held fixed: outcome-only, timing-aware (pays on-time successes more than early ones) and early-gated (pays nothing for an early schedule). Because SimuHome only checks device state in a +-30 s window, an action that fires far too early can still pass, so we report official success (S) and strict on-time success (St) side by side.

## Headline results (benchmark, 50 episodes per split, success / strict)

| Model | QT4-1 | QT4-2 | QT4-3 |
|---|---|---|---|
| Qwen3-4B zero-shot | 0 / 0 | 2 / 0 | 0 / 0 |
| SFT (122 teacher traces) | 12 / 10 | 9 / 0 | 0 / 0 |
| Stage 2: on-policy GRPO, outcome-only reward | 12 / 9 | 14 / 0 | 0 / 0 |
| Stage 3: outcome-only reward | | 10 / 0 | |
| Stage 3: timing-aware reward | | 13 / **2** | |
| Stage 3: early-gated reward | | 13 / 0 | |

GRPO with an outcome-only reward matches SFT on QT4-1 and QT4-3, and all of its extra QT4-2 successes fire early. In Stage 3, timing-aware rewards do not change QT4-2 success significantly (all pairwise McNemar p >= 0.34), but they change behaviour: the timing-aware model reads the triggering appliance in 35/50 episodes (SFT 19, outcome-only 20) and produces the first two strictly on-time QT4-2 successes. Full numbers and tests: [results/analysis/FINDINGS.md](results/analysis/FINDINGS.md); method details: [docs/method.md](docs/method.md); all result tables: [docs/results.md](docs/results.md).

Code and result files still use the development labels (arm A, `b3C`, `v2g`, ...); [docs/method.md](docs/method.md#names-used-in-this-repository) maps them to these names.

## Repository map

| Folder | What is in it |
|---|---|
| [`scripts/`](scripts/) | Our pipeline: SFT, serving, GRPO data builder and trainer, rewards, metrics |
| [`scripts/analysis/`](scripts/analysis/) | Offline analyses that produce every table and figure in the report |
| [`scripts/chains/`](scripts/chains/) | Job chains that ran Stage 1 and Stage 2 on the original single-GPU machine (kept for provenance) |
| [`scripts/specs/`](scripts/specs/) | Launchers for SimuHome evaluation and episode generation, plus spec templates |
| [`scripts/babel/`](scripts/babel/), [`scripts/kaggle/`](scripts/kaggle/) | Cluster (Slurm) jobs and Kaggle notebooks that ran Stage 3 and the Stage 2 test-set evaluation |
| [`src/`](src/), [`prompts/`](prompts/) | The SimuHome simulator, evaluator, agents and prompts (upstream code, small env-knob patches) |
| [`data/`](data/) | Benchmark episodes, Stage 3 training episodes and datasets, Matter cluster docs and their vector index |
| [`results/`](results/) | Metrics per run, per-episode results, training data and logs, and the analysis outputs |
| [`docs/`](docs/) | Longer write-ups: method, data rules, full result tables, reproduction commands |
| [`reports/`](reports/) | Submitted course reports |

## Quickstart

```bash
uv sync --locked                       # Python 3.13 environment for the simulator and analysis scripts
python scripts/analysis/stage3_bench.py      # re-derive the Stage 3 table from the committed per-episode results
python scripts/analysis/stage3_mechanism.py  # GRPO advantages each reward assigns on the Stage 3 rollout pool
scripts/analysis/analyze_all.sh --no-sync    # timing audit, failure breakdown, paired tests and figures for every benchmark run
```

All commands run from the repository root. The analyses need only the committed files; training and evaluation need a GPU, vLLM and the LoRA adapters from the GitHub release `outputs-2026-11-18` (see [docs/method.md](docs/method.md) and [scripts/babel/README.md](scripts/babel/README.md)).

## Reproduce the report

| Report item | Script | Output |
|---|---|---|
| Table 1, main benchmark (S, St, mean reward, McNemar) | `scripts/metrics.py`, `scripts/analysis/analyze_all.sh` | `results/metrics_*.json`, `results/analysis/bench_timing_*` |
| Figure 1a, worked loophole example | `scripts/analysis/plot_timing.py example` | `results/analysis/example_sft_seed48.png` |
| Figure 1b, signed timing error on QT4-2 | `scripts/analysis/analyze_all.sh` (`plot_timing.py hist`) | `results/analysis/hist_bench_qt4-2.png` |
| Figure 2, Stage 2 training curves | `scripts/analysis/plot_training.py OUT.pdf` | figure file given as argument |
| Table 2, Stage 3 behaviour on QT4-2 | `scripts/analysis/stage3_bench.py` | `results/analysis/stage3_summary.txt`, `stage3_episodes.csv` |
| Stage 3 mechanism (advantage per behaviour) | `scripts/analysis/stage3_mechanism.py` | `results/analysis/stage3_mechanism.{txt,csv}` |
| Appendix, dev results (Stages 1 and 2) | `scripts/metrics.py` per run, tabulated by `scripts/analysis/summarize_stage.py` | `results/metrics_pscr_*_dev.json`, `results/metrics_s2A1dev*.json`, `results/RESULTS.md` |
| Appendix, failure breakdown figure | `scripts/analysis/analyze_all.sh` (`failure_taxonomy.py`) | `results/analysis/failures_bench.png`, `bench_failures_*` |
| Appendix, mean reward per outcome | `scripts/analysis/reward_offline.py` | `results/analysis/reward_offline_*` |
| Appendix, strict-success tolerance sweep | `scripts/analysis/tolerance_sweep.py` | printed table |
| Loophole advantage per reward (offline motivation for Stage 3) | `scripts/analysis/loophole_advantage.py` | `results/analysis/loophole_advantage.md` |
| Leakage audit | `scripts/analysis/leak_audit.py` | `results/leak_audit*.txt` |
