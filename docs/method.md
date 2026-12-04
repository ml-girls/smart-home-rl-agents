# Method, data rules and reproduction

This page holds the detailed setup that used to live in the top-level README. Result tables are in [results.md](results.md); the full analysis is in [../results/analysis/FINDINGS.md](../results/analysis/FINDINGS.md).

The earlier README (expert-trace SFT, Qwen3-1.7B exploratory runs, light-SFT study) is in the git history (`README_OLD.md` on the `preetika` branch); the original midway pipeline is on the `midway-legacy` branch. Nothing from either is used in the final results.

## Names used in this repository

The report names every run by what it is. The code and file names still use the short labels from development:

| Name (report and docs) | Reward | Labels in code, data and result files |
|---|---|---|
| Stage 2: on-policy GRPO | outcome-only (`R = S`) | "arm A"; `s2A1*`, `ps2A1`, `armA_babel_*`, `ARM=A` |
| Stage 3: outcome-only model | outcome-only | `b3A`, `pb3A`, `REWARD=bin` |
| Stage 3: timing-aware model | timing-aware (`R = S + 0.5 St + 0.5 dense`) | `b3C`, `pb3C`, `REWARD=v2` |
| Stage 3: early-gated model | early-gated (0 if any goal is more than 60 s early) | `b3D`, `pb3D`, `REWARD=v2g` |
| partial-credit reward (never trained as its own model) | `R = S + 0.5 dense` (report Eq. 1) | `REWARD=eq1`, "Eq. 1", "arm B" |

## Data rules (read this first)

- **No expert / oracle traces.** SFT data are LLM-teacher trajectories (gpt-oss-120b via Fireworks) produced with the unmodified upstream ReAct prompt on separate training episodes, kept only when the simulator scores them a success. No hand-written solution recipes and no hints derived from inspecting dev or benchmark failures. Prompts, tools and scoring rules are identical to upstream SimuHome; our changes to `src/` are optional environment settings (sampling temperature, seed, token limit, reasoning effort, call logging, embeddings endpoint, evaluator checkpoint stride), one simulator robustness fix (a malformed scheduled-workflow step returns a validation error instead of crashing) and the documentation path; see [../src/README.md](../src/README.md).
- **SFT data:** `results/datasets/sft_v2.jsonl` (122 verified trajectories, 66 distinct queries; `data/sft_v2.jsonl` on the training machine). Nothing is added for any model.
- **Splits are disjoint:** SFT episodes (seeds 1001-1300), RL train (`data/train2`, seeds 2001-2500), dev (`data/dev`, QT4-1 seeds 3001-3200), QT4-2 RL train for Stage 3 (`data/train_q2`, 24 episodes, QT4-2 seeds 3002-3032; same seed numbers as dev but a different split, so different episodes), benchmark (upstream, 50 per split). `scripts/analysis/leak_audit.py` finds zero shared queries, home configs or seeds (`results/leak_audit.txt`; `results/leak_audit_train_q2.txt` for `data/train_q2`); `scripts/build_rl_recipe.py` aborts if any training query appears in dev or the benchmark.
- **The benchmark is only used for final numbers.** Dev is used for iteration selection.
- RL rewards come from the simulator's official evaluation of training episodes; the policy never sees gold goals or times.

## Pipeline

| Step | What | Where |
|---|---|---|
| SFT | Qwen3-4B, LoRA r=32 / alpha 64 (all attention + MLP projections), paper recipe (SimuHome Appendix P): Adam, lr 5e-5, batch size 1, 3 epochs, constant lr, loss on assistant turns | `scripts/train_seq.py` (`ACC=1 LR_DECAY=0`) |
| Serving | vLLM, thinking off, 16k context, one LoRA adapter on the merged SFT model | `scripts/serve_lora.sh` |
| Evaluation | ReAct, greedy, 1024-token cap per step, official scoring (stride 1) on the 50-episode benchmark splits | `scripts/specs/run_eval_splits.sh`, `scripts/metrics.py` |
| RL rollouts and dev | 8 samples per episode at T=1.0 for rollouts; greedy for dev. Both are scored at evaluator checkpoint stride 50 (checks fewer ticks of the ±30 s window, so it can only be stricter, never looser); benchmark runs use stride 1 | `scripts/specs/run_policy.sh` |
| RL update | GRPO-style: group-normalised advantages, PPO clipping, k3 KL to the SFT reference (adapter disabled, estimator clamped), token-level loss | `scripts/build_rl_recipe.py`, `scripts/grpo_train2.py` |
| Stage 1 | 12 one-factor runs (recipes R0-R10, with R3 run at two KL weights, R3a and R3b) from the same SFT checkpoint and rollout pool, dev eval each; R11 is a later pilot of a recipe that moves the policy more | `scripts/chains/pscreen_chain.sh`, `scripts/chains/pilot_move.sh` |
| Stage 2 | On-policy GRPO with the outcome-only reward: 3 iterations of 32 QT4-1 episodes x 8 rollouts, one update each with the movement recipe (lr 5e-5, 2 epochs, accumulation 2, up to 120 optimizer steps, KL early stop on the 5-step median); best iteration by dev goes to the benchmark | `scripts/chains/stage2_ab.sh` (`ARM=A`), `scripts/chains/queue_ab.sh` |
| Stage 3 | Does a timing-aware reward stop GRPO from learning the QT4-2 loophole? One shared pool of SFT rollouts (8 at T=1.0 on the 24 QT4-2 training episodes in `data/train_q2`) scored with the outcome-only (`bin`), timing-aware (`v2`) and early-gated (`v2g`) rewards; one GRPO update per reward from SFT with the Stage 2 movement recipe, except that all 192 pool rollouts are trained on (`MAX_SEQ=192`; Stage 2 capped at 120); QT4-2 benchmark. The same pool scored with partial credit (`eq1`) is analysed offline only. Offline motivation: `scripts/analysis/loophole_advantage.py` (`results/analysis/loophole_advantage.md`) | `scripts/babel/stage3.sbatch`, `scripts/kaggle/stage3_arm.ipynb`; results `results/metrics_pb3{A,C,D}.json`, analysis `scripts/analysis/stage3_bench.py`, `scripts/analysis/stage3_mechanism.py` (summary in `results/analysis/FINDINGS.md`) |
| Reporting | Tables, wrong-time examples, auto-publisher | `scripts/analysis/summarize_stage.py`, `scripts/analysis/wrong_time_examples.py`, `scripts/chains/publish_watch.sh` |

### Metrics and rewards

- **Success (S)**: SimuHome's official score. **Strict (St)**: success and every scheduled start within 60 s of the gold time. The evaluator checks device state only in a +-30 s window, so persistent goals ("power on") also pass when the action fires much too early; we therefore report both.
- **Partial-credit reward (Eq. 1 in the report)**: `R = S + 0.5 (0.1 r_req + 0.1 r_valid + 0.4 r_goal + 0.4 r_time)`. The timing term is on for QT4-1; on QT4-2/3 it is off unless `RTIME=1` (inherited from the midway pipeline, now on the `midway-legacy` branch; it affects only the reported mean reward there).
- **Timing-aware reward** (`scripts/reward_v2.py`, `v2`): `R = S + 0.5 St + 0.5 dense`, where the dense term punishes early starts three times more steeply than late ones and penalises duplicate workflows.
- **Early-gated reward** (`v2g`): 0 if any goal is scheduled more than 60 s early, otherwise `1.5 St + 0.5 dense`.
- About half of the generated QT4-1 episodes have ambiguous timing (the query read literally disagrees with the gold times; `scripts/analysis/validate_qt41.py`), which caps all scores.

## Why Stage 3 replaced the original three-arm plan

The original plan compared three rewards (outcome-only, partial credit, timing-aware) as separate on-policy runs of 3 iterations each on QT4-1 (`scripts/chains/stage2_ab.sh`, `ARM=A|B|C`). Only the outcome-only run was completed; it became Stage 2. Its QT4-2 gain turned out to be entirely early "loophole" passes, and QT4-1 has few early passes to penalise, so the reward comparison was moved to QT4-2 and redesigned as Stage 3: one shared rollout pool scored by each reward, so the models differ only in the reward. The partial-credit reward was not trained there; on the same pool its advantages correlate at r = 0.94 with the timing-aware reward's (computed from the `adv_eq1` and `adv_v2` columns of `results/analysis/stage3_mechanism.csv`, written by `scripts/analysis/stage3_mechanism.py`).

Trainer recipe note: a first Stage 2 attempt used lr 2e-5 and 15 optimizer steps per update, which moved the policy very little (KL to SFT about 5e-4; 13/80 on dev after one iteration; discarded). A pilot (R11) showed that lr 5e-5 with 2 epochs and accumulation 2 (120 steps) raises the KL to about 5e-3 without hurting dev, so that "movement recipe" is used in Stages 2 and 3. The KL estimator is clamped (it can explode on rare tokens), and the early-stop guard uses the median of the last 5 steps.

## Reproduce / resume

These commands ran on the training machine and are kept as a record. They need a GPU, vLLM, the adapters from the GitHub release `outputs-2026-11-18`, and the machine layout the scripts assume: `scripts/serve_lora.sh` changes into `~/vllm-env`, and `scripts/specs/run_policy.sh` and `run_eval_splits.sh` change into `~/SimuHome`, so checkpoint paths must be absolute.

```bash
# SFT (teacher traces only), paper recipe
ACC=1 LR_DECAY=0 python scripts/train_seq.py results/datasets/sft_v2.jsonl ~/SimuHome/ckpt/sft4b_paper 3 5e-5 Qwen/Qwen3-4B
# benchmark one model: serve it, run the 50-episode splits, then score the fresh run
scripts/serve_lora.sh ~/SimuHome/ckpt/sft4b_paper_merged sft policy - 8001 0.85
scripts/specs/run_eval_splits.sh psft4t sft 8001 && python scripts/metrics.py psft4t sft
# benchmark the Stage 2 model's saved best adapter (iteration 1)
scripts/serve_lora.sh ~/SimuHome/ckpt/sft4b_paper_merged sft policy ~/SimuHome/ckpt/s2A1i1 8001 0.85
scripts/specs/run_eval_splits.sh ps2A1 policy 8001 && python scripts/metrics.py ps2A1 policy
# one on-policy GRPO run (ARM=A outcome-only is the run that became Stage 2; B and C were planned but never run)
ARM=A RSEED=1 T0_OVERRIDE="LR=5e-5 BETA=0.02 CLIP_LO=0.2 CLIP_HI=0.2 EPOCHS=2 ACC=2 MAX_SEQ=120 LOSS_NORM=tokens KL_STOP=0.1" scripts/chains/stage2_ab.sh
```

**Do not run `scripts/metrics.py` on a clone of this repository.** It scores the raw run folders in `experiments/` (git-ignored, created by the evaluation above), not `results/episodes/`. On a clone `experiments/` is empty, so it would overwrite `results/metrics_<tag>.json` with zero successes. The committed metrics files are the record.

Stage 3 (the three QT4-2 models) and the Babel benchmark of the Stage 2 model run as Slurm jobs; the step-by-step commands are in [../scripts/babel/README.md](../scripts/babel/README.md). The chains in `scripts/chains/`, the launchers in `scripts/specs/` and `scripts/serve_lora.sh` all assume the original machine layout (`~/SimuHome`, `~/vllm-env`, `~/logs`).

Secrets live in `.env` (git-ignored).

## Known limitations

- LoRA (r=32) instead of the paper's full fine-tuning (4B on one 23 GB GPU); lr 5e-5 is on the low side for LoRA, so SFT may be under-trained.
- Our SFT data are 122 QT4-1 trajectories; the paper used 204 across all query types, so QT4-1 numbers are not directly comparable.
- One training run (one seed) per configuration; 80-episode dev and 50-episode benchmark splits cannot resolve differences of a few episodes. Dev selects the best iteration, which flatters the dev number.
- QT4-2 "success" is mostly early-firing luck; use the strict column for transfer claims.
- About half of the generated QT4-1 episodes have ambiguous timing.
