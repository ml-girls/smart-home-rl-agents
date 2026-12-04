# Result tables

All numbers below come from `results/metrics_*.json` and the per-episode results in `results/episodes/`. The analysis behind them (timing audit, failure breakdown, significance tests, Stage 3) is in [../results/analysis/FINDINGS.md](../results/analysis/FINDINGS.md); the auto-generated dev tables are in [../results/RESULTS.md](../results/RESULTS.md) (written during Stages 1 and 2 under the original plan, so its "Stage 3" and "A / B / C, two replicates" wording refers to runs that were later replaced by the Stage 3 described here).

Names follow the report; [method.md](method.md#names-used-in-this-repository) maps them to the labels used in code and file names.

## Status (final write-up of this phase)

| Done | Not run (scripts are in the repo) |
|---|---|
| SFT on teacher traces (paper recipe); base and SFT benchmarks (QT4-1/2/3, success and strict) | A trained partial-credit model (analysed offline on the Stage 3 pool instead) |
| Stage 1: 12 one-factor RL runs (recipes R0-R10, with R3 at two KL weights) + the movement pilot R11, dev eval each | A second random seed for Stage 2 and for each Stage 3 model |
| **Stage 2**, on-policy GRPO with the outcome-only reward: 3 iterations, dev eval after each; benchmark of iteration 1 on QT4-1/2/3 (QT4-2 on Kaggle fp16, QT4-1/3 on Babel) | Second-model study (Gemma3-4B-it: only groundwork) |
| Leakage audit, strict-timing audit with a worked example; **Stage 3** (outcome-only, timing-aware and early-gated rewards on one shared QT4-2 rollout pool, benchmarked) | |

**Bottom line:** on the 80-episode dev set, Stage 2 on-policy GRPO beats SFT by 6 successes at iterations 1 and 3 (18/80 vs 12/80; p = 0.07 at iteration 1 and p = 0.18 at iteration 3), but on the benchmark it matches SFT on QT4-1 (12/50) and QT4-3 (0/50), and its 14/50 on QT4-2 are all early loophole passes. In Stage 3, timing-aware rewards leave QT4-2 success unchanged (outcome-only 10, timing-aware 13, early-gated 13 of 50; all p ≥ 0.34) but make the policy read the triggering appliance and schedule on time more often, including the first two strictly on-time QT4-2 successes (timing-aware model). Details: `results/analysis/FINDINGS.md`.

## Benchmark

**Benchmark, 50 episodes per split, same vLLM / harness / settings for every row** (success, strict in parentheses):

| Model | QT4-1 | QT4-2 (transfer) | QT4-3 (transfer) |
|---|---|---|---|
| Base Qwen3-4B, zero-shot | 0/50 (0) | 2/50 (0) | 0/50 (0) |
| SFT (paper recipe, teacher traces) | 12/50 (10) | 9/50 (0) | 0/50 (0) |
| Stage 2: on-policy GRPO, outcome-only (iteration 1, best by dev) | 12/50 (9) | 14/50 (0) | 0/50 (0) |
| Stage 3: outcome-only reward | | 10/50 (0) | |
| Stage 3: timing-aware reward | | 13/50 (2) | |
| Stage 3: early-gated reward | | 13/50 (0) | |

Mean reward (QT4-1 / QT4-2 / QT4-3): base 0.045 / 0.117 / 0.026; SFT 0.557 / 0.361 / 0.047; Stage 2 0.567 / 0.506 / 0.033. Stage 3 mean partial-credit reward on QT4-2: outcome-only 0.392, timing-aware 0.523, early-gated 0.490. Stage 2's QT4-2 run was on Kaggle (fp16), its QT4-1 / QT4-3 runs and all Stage 3 models on Babel (bf16). Stage 3 behaviour (anchor reads, on-time scheduling) and its significance tests are in FINDINGS.md, section "Stage 3".

SimuHome paper, for reference: Gemma3-4B-it 0/2/0% zero-shot and 4/4/0% after SFT; Qwen3-32B SFT 26/20/12%. Midway pipeline (`midway-legacy` branch, Qwen3-4B-Instruct SFT): 3/50 (strict 3), 10/50 (strict 5), 0/50.

**Why strict matters (QT4-2).** All 9 of our SFT's QT4-2 successes fired 1.5 to 89 minutes early (strict 0). Worked example (seed 48): *"27 minutes after the dishwasher 1 in the kitchen finishes, power on AC 1 in the kitchen to cooling and set fan to 70 percent and power on light 1 in the office."* The dishwasher finishes at minute 89, so the gold time is minute 116. The agent scheduled everything for minute 27 (89 minutes early); the benchmark still scored it a success because the devices stay on, and strict success is a fail. More in [results/wrong_time_examples.md](../results/wrong_time_examples.md).

**Dev, 80 held-out QT4-1 episodes, one GRPO update per recipe from the SFT checkpoint (Stage 1); SFT = 12/80:**

| Run | Change vs R0 | Success | Strict | Mean R |
|---|---|---|---|---|
| R0 | baseline: binary reward, clip 0.2/0.2, KL 0.02 | 15 | 12 | 0.498 |
| R1 | partial-credit reward (Eq. 1) | 13 | 10 | 0.470 |
| R2 | Dr.GRPO (no std / length normalisation) | 13 | 11 | 0.466 |
| R3a / R3b | KL beta 0 / 0.1 | 13 / 12 | 10 / 9 | 0.473 / 0.460 |
| R4 | clip-higher (0.2 / 0.28) | 15 | 12 | 0.505 |
| R5 | dynamic sampling (informative groups only) | 10 | 8 | 0.431 |
| R6 | curriculum (hardest informative groups first) | 15 | 11 | 0.503 |
| R7 | exploration (T=1.2 pool + entropy bonus) | 14 | 13 | 0.472 |
| R8 | +0.5 advantage on successful rollouts | 16 | 14 | 0.515 |
| R9 | turn-level credit on `schedule_workflow` turns | 14 | 10 | 0.485 |
| R10 | RL from the base model (no SFT) | 0 | 0 | 0.056 |
| R11 | movement recipe on R0's data: lr 5e-5, 2 epochs, 120 steps | 13 | 10 | 0.454 |

Single-update gains over SFT are 0 to +4 episodes of 80, within noise (95% intervals overlap). With the original recipe the policy barely moves in one update (KL to SFT about 5e-4, PPO clip active on under 1% of tokens), so lr and number of steps, not KL or clipping, limit progress. RL without SFT does not get off the ground (0% rollout success).

**Stage 2, on-policy GRPO with the outcome-only reward: dev, 80 QT4-1 episodes, SFT = 12/80 (strict 10):**

| After iteration | Success | Strict | Mean R |
|---|---|---|---|
| 1 (best by dev) | 18/80 (22.5%) | 15 | 0.556 |
| 2 | 12/80 | 8 | 0.455 |
| 3 | 18/80 (22.5%) | 14 | 0.542 |

+6 successes over SFT at iterations 1 and 3 and level with SFT at iteration 2; intervals still overlap (about 15-33% vs 9-24%), and dev also selects the iteration, so this is directional, not significant.

## Outputs in this repository

| Path | Contents |
|---|---|
| `results/` | metrics JSONs per run, `RESULTS.md`, `wrong_time_examples.md`, `leak_audit.txt`, training logs (KL / clip / ratio per step), `pscreen.log` (pipeline log) |
| `results/analysis/` | strict-timing audit, failure breakdown, McNemar tests and timing-aware vs partial-credit rewards on the benchmarks, Stage 3 behaviour and reward signal (`FINDINGS.md`; scripts `timing_audit.py`, `failure_taxonomy.py`, `paired_stats.py`, `reward_v2.py`, `plot_timing.py`) |
| `results/episodes/` | per-episode results (scores, tool calls, raw responses) for the base and SFT benchmarks, every Stage 1 and Stage 2 dev run, the Stage 2 QT4-2 benchmark (its QT4-1 / QT4-3 Babel runs are summarised in `results/metrics_armA_babel_{1,3}.json` only; their per-episode files were not committed), and Stage 3 |
| `results/datasets/` | SFT training data, the RL training datasets of every Stage 1 recipe and of the 3 Stage 2 iterations (Stage 3 records are in `data/b3*.jsonl`) |
| `results/logs/` | training and queue logs |
| GitHub release `outputs-2026-11-18` | LoRA adapters: SFT (`sft4b_paper`) and Stage 2 iteration 1 (best by dev). Too large for git (about 245 MB each). Merge `sft4b_paper` into Qwen3-4B with PEFT `merge_and_unload()` to rebuild the SFT base. |

Rollout traces (1.4 GB) and all other checkpoints (83 GB) are not committed.

