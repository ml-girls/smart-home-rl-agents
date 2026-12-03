# SimuHome: does RL from simulator feedback beat SFT? (Qwen3-4B, QT4-1)

Small (4B) models score near 0% on SimuHome's workflow-scheduling queries. We train on **QT4-1 only** (time-based scheduling) and test transfer to **QT4-2** (event-driven) and **QT4-3** (coordinated). The question: does GRPO with simulator rewards help beyond what SFT gives, and does the reward design matter?

> The earlier README (expert-trace SFT, Qwen3-1.7B exploratory runs, light-SFT study) is in the git history (`README_OLD.md` on the `preetika` branch); the original midway pipeline is on the `midway-legacy` branch. Nothing from either is used in the results below.

## Status (final write-up of this phase)

| Done | Not run (scripts are in the repo) |
|---|---|
| SFT on teacher traces (paper recipe); base and SFT benchmarks (QT4-1/2/3, success and strict) | Arm **B** (partial credit) of the controlled comparison; Stage 3 arm B (Eq. 1, array task 3) |
| Stage 1: 11 one-factor RL recipes (R0-R10) + the movement pilot R11, dev eval each | Second replicate of the A/B/C comparison; a second LoRA seed for the Stage 3 arms |
| Controlled comparison, **arm A** (outcome-only reward): 3 iterations, dev eval after each; benchmark of iteration 1 on QT4-1/2/3 (QT4-2 on Kaggle fp16, QT4-1/3 on Babel) | Second-model study (Gemma3-4B-it: only groundwork) |
| Leakage audit, strict-timing audit with a worked example; **Stage 3** (A / C / D rewards on one shared QT4-2 rollout pool, benchmarked) | |

**Bottom line:** on the 80-episode dev set, arm A beats SFT by 6 successes at iterations 1 and 3 (18/80 vs 12/80, p = 0.07), but on the benchmark it matches SFT on QT4-1 (12/50) and QT4-3 (0/50), and its 14/50 on QT4-2 are all early loophole passes. In Stage 3, timing-aware rewards leave QT4-2 success unchanged (A 10, C 13, D 13 of 50; all p ≥ 0.34) but make the policy read the triggering appliance and schedule on time more often, including the first two strictly on-time QT4-2 successes (arm C). Details: `results/analysis/FINDINGS.md`.

## Repository layout

| Path | What |
|---|---|
| `scripts/` | the pipeline behind every reported number: SFT (`build_sft.py`, `train_seq.py`), serving (`serve_lora.sh`), RL data + trainer (`build_rl_recipe.py`, `grpo_train2.py`), chains for Stage 1 / controlled comparison / Stage 3, metrics, leak audit, analysis (`timing_audit.py`, `failure_taxonomy.py`, `paired_stats.py`, `reward_v2.py`, `plot_timing.py`; `analyze_all.sh` reruns all of it on every benchmark run); Slurm jobs for the Babel cluster incl. Stage 3 in `scripts/babel/` |
| `scripts/specs/` | evaluation and generation launchers (`run_policy.sh`, `run_eval_splits.sh`, ...) and the base spec template; per-run specs are generated here at run time (git-ignored) |
| `results/` | metrics JSONs, `RESULTS.md`, training logs, leak audit; `episodes/` per-episode results, `datasets/` SFT + RL training data, `logs/` run logs, `analysis/` strict-timing, failure and significance analysis (`FINDINGS.md`) |
| `reports/` | submitted reports (midway PDF) |
| `src/`, `prompts/` | the SimuHome simulator, evaluator and agents (upstream, with small env-knob patches) and their prompts |
| `data/` | benchmark episodes, Matter cluster docs and their vector index (used by the `get_cluster_doc` tool) |

## Data rules (read this first)

- **No expert / oracle traces.** SFT data are LLM-teacher trajectories (gpt-oss-120b via Fireworks) produced with the unmodified upstream ReAct prompt on separate training episodes, kept only when the simulator scores them a success. No hand-written solution recipes and no hints derived from inspecting dev or benchmark failures. Prompts and tool descriptions are identical to upstream SimuHome; our source changes are env knobs for sampling, logging, embeddings and the rollout checkpoint stride.
- **SFT data:** `data/sft_v2.jsonl` only (122 verified trajectories, 66 distinct queries). Nothing is added for any model.
- **Splits are disjoint:** SFT episodes (seeds 1001-1300), RL train (`data/train2`, seeds 2001-2500), dev (`data/dev`, QT4-1 seeds 3001-3200), QT4-2 RL train for Stage 3 (`data/train_q2`, 24 episodes, QT4-2 seeds 3002-3032; same seed numbers as dev but a different split, so different episodes), benchmark (upstream, 50 per split). `scripts/leak_audit.py` finds zero shared queries, home configs or seeds (`results/leak_audit.txt`; `results/leak_audit_train_q2.txt` for `data/train_q2`); `scripts/build_rl_recipe.py` aborts if any training query appears in dev or the benchmark.
- **The benchmark is only used for final numbers.** Dev is used for iteration selection.
- RL rewards come from the simulator's official evaluation of training episodes; the policy never sees gold goals or times.

## Pipeline

| Step | What | Where |
|---|---|---|
| SFT | Qwen3-4B, LoRA r=32 / alpha 64 (all attention + MLP projections), paper recipe (SimuHome Appendix P): Adam, lr 5e-5, batch size 1, 3 epochs, constant lr, loss on assistant turns | `scripts/train_seq.py` (`ACC=1 LR_DECAY=0`) |
| Serving | vLLM, thinking off, 16k context, one LoRA adapter on the merged SFT model | `scripts/serve_lora.sh` |
| Evaluation | ReAct, greedy, 1024-token cap per step, official scoring (stride 1) on the 50-episode benchmark splits | `scripts/specs/run_eval_splits.sh`, `scripts/metrics.py` |
| RL rollouts | 8 samples per episode, T=1.0, scoring at checkpoint stride 50 (stricter, never looser) | `scripts/specs/run_policy.sh` |
| RL update | GRPO-style: group-normalised advantages, PPO clipping, k3 KL to the SFT reference (adapter disabled, estimator clamped), token-level loss | `scripts/build_rl_recipe.py`, `scripts/grpo_train2.py` |
| Stage 1 | 11 one-factor recipes (R0-R10) from the same SFT checkpoint and rollout pool, dev eval each; R11 is a later pilot of a recipe that moves the policy more | `scripts/pscreen_chain.sh`, `scripts/pilot_move.sh` |
| Controlled reward comparison | Arms A / B / C (below), same SFT start and seeded LoRA init, same episodes, rollouts and budget, only the reward differs. Trainer recipe: lr 5e-5, 2 epochs, accumulation 2 (120 optimizer steps per iteration), KL early-stop guard on the 5-step median | `scripts/stage2_ab.sh`, `scripts/queue_ab.sh` |
| Stage 3 | Does a timing-aware reward stop GRPO from learning the QT4-2 loophole? One shared pool of SFT rollouts (8 at T=1.0 on the 24 QT4-2 training episodes in `data/train_q2`) scored as D = early-gated v2 (`REWARD=v2g`), A = outcome only (`bin`), C = v2; one GRPO update per arm from SFT with arm A's recipe; QT4-2 benchmark. Offline motivation: `scripts/loophole_advantage.py` (`results/analysis/loophole_advantage.md`) | `scripts/babel/stage3.sbatch`, `scripts/kaggle/stage3_arm.ipynb`; results `results/metrics_pb3{A,C,D}.json`, analysis `scripts/stage3_bench.py`, `scripts/stage3_mechanism.py` (summary in `results/analysis/FINDINGS.md`) |
| Reporting | Tables, wrong-time examples, auto-publisher | `scripts/summarize_stage.py`, `scripts/wrong_time_examples.py`, `scripts/publish_watch.sh` |

### Metrics and rewards

- **Success (S)**: SimuHome's official score. **Strict (St)**: success and every scheduled start within 60 s of the gold time. The evaluator checks device state only in a +-30 s window, so persistent goals ("power on") also pass when the action fires much too early; we therefore report both.
- **Eq. 1 reward (partial credit)**: `R = S + 0.5 (0.1 r_req + 0.1 r_valid + 0.4 r_goal + 0.4 r_time)`. The timing term is on for QT4-1; on QT4-2/3 it is off unless `RTIME=1` (inherited from `main`; it affects only the reported mean reward there, since training is QT4-1 only).
- About half of the generated QT4-1 episodes have ambiguous timing (the query read literally disagrees with the gold times; `scripts/validate_qt41.py`), which caps all scores.

## The three arms (controlled reward comparison)

All arms start from the same SFT checkpoint with the same seeded LoRA init, use the same training episodes, rollout counts and sampling seeds, the same number of training sequences and steps, and the same hyper-parameters. Success boost and turn-level credit are off. **Only the reward differs:**

| Arm | Reward | What it encodes |
|---|---|---|
| **A** | outcome-only: `R = S` | plain pass/fail; sparse, and cannot tell an on-time success from one that fired far too early |
| **B** | partial credit (Eq. 1) | dense signal: required tool calls, valid format, goals met, a timing term |
| **C** | timing-aware v2 (`scripts/reward_v2.py`): `R = S + 0.5 St + 0.5 dense_v2` | strict-success bonus, asymmetric early-start penalty, penalty for duplicate workflows |

Each arm runs 3 on-policy iterations (32 training episodes x 8 samples, 120 sequences per update), is evaluated on dev after every iteration, and its best-dev iteration is meant to be benchmarked on QT4-1/2/3. **Only arm A (replicate 1) was run.**

Trainer recipe note: a first attempt used lr 2e-5 and 15 optimizer steps per update, which moved the policy very little (KL to SFT about 5e-4; arm A scored 13/80 after one such iteration; discarded). A pilot (R11) showed that lr 5e-5 with 2 epochs and accumulation 2 (120 steps) moves the KL to about 5e-3 without hurting dev, so that recipe is used. The KL estimator is clamped (it can explode on rare tokens), and the early-stop guard uses the median of the last 5 steps so that all arms train the same number of steps.

## Results

Auto-generated tables are in [results/RESULTS.md](results/RESULTS.md).

**Benchmark, 50 episodes per split, same vLLM / harness / settings for every row** (success, strict in parentheses):

| Model | QT4-1 | QT4-2 (transfer) | QT4-3 (transfer) |
|---|---|---|---|
| Base Qwen3-4B, zero-shot | 0/50 (0) | 2/50 (0) | 0/50 (0) |
| SFT (paper recipe, teacher traces) | 12/50 (10) | 9/50 (0) | 0/50 (0) |
| SFT + GRPO, arm A (best dev iteration) | not completed | not completed | not completed |

Mean reward (QT4-1 / QT4-2 / QT4-3): base 0.045 / 0.117 / 0.026; SFT 0.557 / 0.361 / 0.047.

SimuHome paper, for reference: Gemma3-4B-it 0/2/0% zero-shot and 4/4/0% after SFT; Qwen3-32B SFT 26/20/12%. `main` branch (Qwen3-4B-Instruct SFT): 3/50 (strict 3), 10/50 (strict 5), 0/50.

**Why strict matters (QT4-2).** All 9 of our SFT's QT4-2 successes fired 8-89 minutes early (strict 0). Worked example (seed 48): *"27 minutes after the dishwasher 1 in the kitchen finishes, power on AC 1 in the kitchen to cooling and set fan to 70 percent and power on light 1 in the office."* The dishwasher finishes at minute 89, so the gold time is minute 116. The agent scheduled everything for minute 27 (89 minutes early); the benchmark still scored it a success because the devices stay on, and strict success is a fail. More in [results/wrong_time_examples.md](results/wrong_time_examples.md).

**Dev, 80 held-out QT4-1 episodes, one GRPO update per recipe from the SFT checkpoint (Stage 1); SFT = 12/80:**

| Run | Change vs R0 | Success | Strict | Mean R |
|---|---|---|---|---|
| R0 | baseline: binary reward, clip 0.2/0.2, KL 0.02 | 15 | 12 | 0.498 |
| R1 | Eq. 1 shaped reward | 13 | 10 | 0.470 |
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

**Controlled comparison, arm A (outcome-only reward), replicate 1: dev, 80 QT4-1 episodes, SFT = 12/80 (strict 10):**

| After iteration | Success | Strict | Mean R |
|---|---|---|---|
| 1 (best by dev) | 18/80 (22.5%) | 15 | 0.556 |
| 2 | 12/80 | 8 | 0.455 |
| 3 | 18/80 (22.5%) | 14 | 0.542 |

+6 successes over SFT at iterations 1 and 3 and level with SFT at iteration 2; intervals still overlap (about 15-33% vs 9-24%), and dev also selects the iteration, so this is directional, not significant.

## Outputs in this repo

| Path | Contents |
|---|---|
| `results/` | metrics JSONs per run, `RESULTS.md`, `wrong_time_examples.md`, `leak_audit.txt`, training logs (KL / clip / ratio per step), `pscreen.log` (pipeline log) |
| `results/analysis/` | strict-timing audit, failure breakdown, McNemar tests and reward v2 vs Eq. 1 on the base and SFT benchmarks (`FINDINGS.md`; scripts `timing_audit.py`, `failure_taxonomy.py`, `paired_stats.py`, `reward_v2.py`, `plot_timing.py`) |
| `results/episodes/` | per-episode results (scores, tool calls, raw responses) for the base and SFT benchmarks, every Stage 1 dev run and arm A's dev runs |
| `results/datasets/` | SFT training data, the RL training datasets of every Stage 1 recipe and of arm A's 3 iterations |
| `results/logs/` | training and queue logs |
| GitHub release `outputs-2026-11-18` | LoRA adapters: SFT (`sft4b_paper`) and arm A iteration 1 (best by dev). Too large for git (253 MB each). Merge `sft4b_paper` into Qwen3-4B with PEFT `merge_and_unload()` to rebuild the SFT base. |

Rollout traces (1.4 GB) and all other checkpoints (83 GB) are not committed.

## Reproduce / resume

```bash
# SFT (teacher traces only), paper recipe
ACC=1 LR_DECAY=0 python scripts/train_seq.py data/sft_v2.jsonl ckpt/sft4b_paper 3 5e-5 Qwen/Qwen3-4B
# benchmark one model (serve first, e.g. scripts/serve_lora.sh ckpt/sft4b_paper_merged sft policy - 8001 0.85)
scripts/specs/run_eval_splits.sh psft4t sft 8001 && python scripts/metrics.py psft4t sft
# benchmark arm A's saved best adapter (the missing test-set number)
scripts/serve_lora.sh ckpt/sft4b_paper_merged sft policy ckpt/s2A1i1 8001 0.85
scripts/specs/run_eval_splits.sh ps2A1 policy 8001 && python scripts/metrics.py ps2A1 policy
# remaining arms / replicates (A: bin, B: eq1, C: v2); the trainer recipe is in ~/logs/move_T0.txt format (T0_OVERRIDE)
ARM=B RSEED=1 T0_OVERRIDE="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=2 ACC=2 MAX_SEQ=120 LOSS_NORM=tokens KL_STOP=0.1" scripts/stage2_ab.sh
```

Secrets live in `.env` (git-ignored).

## Known limitations

- LoRA (r=32) instead of the paper's full fine-tuning (4B on one 23 GB GPU); lr 5e-5 is on the low side for LoRA, so SFT may be under-trained.
- Our SFT data are 122 QT4-1 trajectories; the paper used 204 across all query types, so QT4-1 numbers are not directly comparable.
- Single runs; 80-episode dev and 50-episode benchmark splits cannot resolve differences of a few episodes. Dev selects the best iteration, which flatters the dev number.
- QT4-2 "success" is mostly early-firing luck; use the strict column for transfer claims.
- About half of the generated QT4-1 episodes have ambiguous timing.
