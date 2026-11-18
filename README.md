# SimuHome: does RL from simulator feedback beat SFT? (Qwen3-4B, QT4-1)

Small (4B) models score near 0% on SimuHome's workflow-scheduling queries. We train on **QT4-1 only** (time-based scheduling) and test transfer to **QT4-2** (event-driven) and **QT4-3** (coordinated). The question: does GRPO with simulator rewards help beyond what SFT gives, and which reward design matters?

> The earlier README (expert-trace SFT, Qwen3-1.7B exploratory runs, light-SFT study) is archived in [README_OLD.md](README_OLD.md). Nothing from it is used in the results below.

## Data rules (read this first)

- **No expert / oracle traces.** SFT data are LLM-teacher trajectories (gpt-oss-120b via Fireworks) produced with the unmodified upstream ReAct prompt on separate training episodes, kept only when the simulator scores them a success. No hand-written solution recipes and no hints derived from inspecting dev or benchmark failures. Prompts and tool descriptions are identical to upstream SimuHome; our source changes are env knobs for sampling, logging, embeddings and the rollout checkpoint stride.
- **SFT data:** `data/sft_v2.jsonl` only (122 verified trajectories, 66 distinct queries). Nothing is added for any model.
- **Splits are disjoint:** SFT episodes (seeds 1001-1300), RL train (`data/train2`, seeds 2001-2500), dev (`data/dev`, seeds 3001-3200), benchmark (upstream, 50 per split). `scripts/leak_audit.py` finds zero shared queries, home configs or seeds (output in `results/leak_audit.txt`); `scripts/build_rl_recipe.py` aborts if any training query appears in dev or the benchmark.
- **The benchmark is only used for final numbers.** Dev is used for iteration selection.
- RL rewards come from the simulator's official evaluation of training episodes; the policy never sees gold goals or times.

## Pipeline

| Step | What | Where |
|---|---|---|
| SFT | Qwen3-4B, LoRA r=32 / alpha 64 (all attention + MLP projections), paper recipe (SimuHome Appendix P): Adam, lr 5e-5, batch size 1, 3 epochs, constant lr, loss on assistant turns | `scripts/train_seq.py` (`ACC=1 LR_DECAY=0`) |
| Serving | vLLM, thinking off, 16k context, one LoRA adapter on the merged SFT model | `scripts/serve_lora.sh` |
| Evaluation | ReAct, greedy, 1024-token cap per step, official scoring (stride 1) on the 50-episode benchmark splits | `specs/run_eval_splits.sh`, `scripts/metrics.py` |
| RL rollouts | 8 samples per episode, T=1.0, scoring at checkpoint stride 50 (stricter, never looser) | `specs/run_policy.sh` |
| RL update | GRPO-style: group-normalised advantages, PPO clipping, k3 KL to the SFT reference (adapter disabled), token-level loss | `scripts/build_rl_recipe.py`, `scripts/grpo_train2.py` |
| Stage 1 | 11 one-factor recipes (R0-R10) from the same SFT checkpoint and rollout pool, dev eval each | `scripts/pscreen_chain.sh` |
| Controlled reward comparison | Arms A / B / C, same SFT start and seeded LoRA init, same episodes and budget, only the reward differs; 2 replicates | `scripts/stage2_ab.sh`, `scripts/queue_ab.sh` |
| Stage 3 | Stronger on-policy run (validated episodes, 16 samples per episode, higher lr); runs only if time remains | `scripts/stage3_chain.sh` |
| Reporting | Tables, wrong-time examples, auto-push to this branch every 15 min | `scripts/summarize_stage.py`, `scripts/wrong_time_examples.py`, `scripts/publish_watch.sh` |

### Metrics and rewards

- **Success (S)**: SimuHome's official score. **Strict (St)**: success and every scheduled start within 60 s of the gold time. The evaluator checks device state only in a +-30 s window, so persistent goals ("power on") also pass when the action fires much too early; we therefore report both.
- **Eq. 1 reward (partial credit)**: `R = S + 0.5 (0.1 r_req + 0.1 r_valid + 0.4 r_goal + 0.4 r_time)`. The timing term is on for QT4-1; on QT4-2/3 it is off unless `RTIME=1` (inherited from `main`; it affects only the reported mean reward there, since training is QT4-1 only).
- **Outcome-only reward**: `S`. **Timing-aware reward v2** (`scripts/reward_v2.py`): adds a strict-success bonus, an asymmetric early-start penalty and a penalty for duplicate workflows.
- About half of the generated QT4-1 episodes have ambiguous timing (the query read literally disagrees with the gold times; `scripts/validate_qt41.py`), which caps all scores; Stage 3 and the validated-subset columns use unambiguous episodes only.

## Results so far

Full, auto-updated tables (including the A/B/C arms) are in [results/RESULTS.md](results/RESULTS.md). Snapshot of what is final:

**Benchmark, 50 episodes per split, same vLLM / harness / settings for every row** (success, strict in parentheses):

| Model | QT4-1 | QT4-2 (transfer) | QT4-3 (transfer) |
|---|---|---|---|
| Base Qwen3-4B, zero-shot | 0/50 (0) | 2/50 (0) | 0/50 (0) |
| SFT (paper recipe, teacher traces) | 12/50 (10) | 9/50 (0) | 0/50 (0) |

SimuHome paper, for reference: Gemma3-4B-it 0/2/0% zero-shot and 4/4/0% after SFT; Qwen3-32B SFT 26/20/12%. On QT4-2, all 9 of our SFT successes fired 8-89 minutes early (strict 0).

**Stage 1 (one GRPO update per recipe from the SFT checkpoint; dev = 80 QT4-1 episodes; SFT = 12/80):**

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

Honest reading: single-update gains over SFT are 0 to +4 episodes of 80, within noise (95% intervals overlap). The policy barely moves in one update (KL to SFT about 5e-4, PPO clip active on under 1% of tokens), so lr and number of steps, not KL or clipping, limit progress. RL without SFT does not get off the ground (0% rollout success). The controlled A/B/C comparison and the transfer check on QT4-2/3 are still running; see `results/RESULTS.md`.

## Reproduce

```bash
# SFT (teacher traces only), paper recipe
ACC=1 LR_DECAY=0 python scripts/train_seq.py data/sft_v2.jsonl ckpt/sft4b_paper 3 5e-5 Qwen/Qwen3-4B
# benchmark one model (serve first, e.g. scripts/serve_lora.sh ckpt/sft4b_paper_merged sft policy - 8001 0.85)
specs/run_eval_splits.sh psft4t sft 8001 && python scripts/metrics.py psft4t sft
# controlled reward comparison, one arm / replicate (A: bin, B: eq1, C: v2)
ARM=A RSEED=1 scripts/stage2_ab.sh
```

Secrets live in `.env` (git-ignored). Checkpoints, traces and raw episodes are not committed.

## Known limitations

- LoRA (r=32) instead of the paper's full fine-tuning (4B on one 23 GB GPU); lr 5e-5 is on the low side for LoRA, so SFT may be under-trained.
- Our SFT data are 122 QT4-1 trajectories; the paper used 204 across all query types, so QT4-1 numbers are not directly comparable.
- Single runs per row unless a second replicate is listed; 50-episode splits cannot resolve differences of a few episodes.
- QT4-2 "success" is mostly early-firing luck; use the strict column for transfer claims.
