> **ARCHIVED README.** This is the previous README. It describes the expert-trace (programmatic oracle) SFT, the Qwen3-1.7B exploratory runs and the light-SFT study. Those experiments are **not** used in the current results; see README.md for the current teacher-trace-only pipeline.

# SimuHome: RL from Simulator Feedback (qt4-1)

Phase 1 (Qwen3-1.7B, teacher traces) is below; **Phase 2 (Qwen3-4B, expert traces, QT4-1/2/3) is at the end.** The LaTeX report is in `report/`.

## Question
Can RL feedback from the simulator improve small (1-2B) agents on **qt4-1** (multi-step timed scheduling) beyond what SFT gives?

## Setup
- **Model:** Qwen3-1.7B (thinking off), LoRA, served with vLLM on one L4. **Agent:** ReAct (trained and evaluated); HiAgent base only.
- **Test:** qt4-1 benchmark seeds 1-50 (feasible and infeasible), greedy decoding, official scoring. Feasible is programmatic; infeasible uses a 3-judge panel (`gpt-oss-120b` via Fireworks, not the paper's judge).
- **Train:** 298 generated feasible episodes (seeds 1001-1300), disjoint from the benchmark.

## What we did, step by step
1. **Baselines.** We ran the untrained model with ReAct and HiAgent on all 100 episodes per agent; it scores 0/50 everywhere, mostly from malformed tool-call JSON.
2. **SFT.** A teacher (gpt-oss-120b) solved 9-13% of train episodes per sampling pass, and we kept only verified successes (50 episodes in v1, 66 in v2). LoRA SFT on those multi-turn traces (loss on assistant turns only) lifts ReAct feasible from 0% to 22%.
3. **GRPO-style RL on top of SFT.** From the SFT model we sampled 8 rollouts per episode at T=1.0 on 48 train episodes, scored them with the simulator (1 for pass; partial credit for goals met; -0.2 for stalling or context overflow), and used GRPO's group-normalised advantages. The update is plain REINFORCE on mean token log-prob (no PPO clipping, no KL, 87 minibatch steps on one batch), with negative advantages scaled by 0.3; it did not beat SFT.
4. **RFT.** The same SFT-model rollouts were filtered to successes only and fine-tuned on (2 epochs); it was slightly worse than SFT.
5. **SFT-more (control).** SFT on all 122 teacher records (3 epochs) to test whether more imitation data beats RL; evaluation is running.
6. **Diagnosis and expert traces.** Inspecting outputs showed 35 of 39 SFT failures use the right devices but the wrong action: dimmer levels and freezer/refrigerator setpoints are read-only and must be set with `MoveToLevel` / `SetTemperature`, and TVs need `On` then `Play`. A programmatic expert built from these recipes passes all 298 train episodes under the official scorer, so we replay it through the real ReAct agent to get authentic traces covering every device type (SFT on them and RL on top are next).

## Results (success rate, ReAct, seeds 1-50, one run each)
| Condition | Feasible | Goals met | Infeasible |
|---|---|---|---|
| Base Qwen3-1.7B | 0/50 (0%) | 1/35 | 0/50 |
| SFT (50 teacher episodes) | **11/50 (22.0%)** | 71/151 | 0/50 |
| SFT + GRPO-style (damped negatives) | 10/50 (20.0%) | 68/138 | 0/50 |
| SFT + RFT (successes only) | 8/50 (16.0%) | 61/134 | 0/50 |
| SFT-more (122 teacher records) | not finished (1.7B stopped) | - | - |

HiAgent base: 0/50 feasible, 0/50 infeasible; HiAgent was not trained. Infeasible stays at 0 because training only used feasible episodes.
With 50 episodes per cell, 8-11 successes are statistically indistinguishable (22% has roughly a 12-36% interval).

## Why RL did not help yet
Goal success by device type for the SFT model: on/off light 19/23, air purifier 15/17, dehumidifier 13/18, fan 6/8, window covering 13/24, but **dimmable light 0/18, freezer 0/12, refrigerator 0/10, TV 0/4, heat pump 1/6**. SFT rollouts also had 0% success on those types, and the teacher never solved a freezer or refrigerator episode (0/55), so every rollout group was all-zero and GRPO had no signal to learn from. Other issues: occasional time arithmetic errors (e.g. `12:64:06`) and picking the wrong device (5 of 39 failures).

## Next steps
- Evaluate SFT on expert traces, then rerun the GRPO-style update from it, with 16 rollouts per episode, several iterations on fresh episodes, and a KL term or clipping.
- Evaluate on a larger held-out dev set (about 200 generated episodes) to reduce noise; keep the benchmark for the final test.
- Add a reward for infeasible cases (explain the conflict); debug HiAgent evaluation errors (47/50 end in "Evaluation Runtime Error"), then train HiAgent.
- Try Qwen3-4B and 3 seeds.

## Notes
- Rollouts and expert replays use `EVAL_CHECKPOINT_STRIDE=50` (stricter scoring, never looser); reported benchmark numbers use stride 1.
- The expert traces are programmatic demonstrations, not LLM output. SFT episodes and GRPO rollouts share the 298 train seeds; the benchmark seeds are never used for training.
- Scripts: `specs/run_policy.sh`, `scripts/build_sft.py`, `scripts/build_rl.py`, `scripts/train_seq.py`, `scripts/oracle.py`, `scripts/oracle_traces.py`, `scripts/summarize.py`. Secrets live in `.env` (git-ignored); cluster-doc embeddings use Fireworks `qwen3-embedding-8b`.

## Phase 2: Qwen3-4B on QT4-1/2/3 (expert-trace SFT, GRPO with clipping and KL)
**Setup.** Qwen3-4B (thinking off, bf16, vLLM), ReAct, greedy, 1024-token cap per step, 50 benchmark episodes per split (missing or infrastructure-failed episodes count as failures). Training uses QT4-1 only; QT4-2/3 are held-out. Metrics: S (score = 1), St (S and every goal's nearest scheduled workflow within 60 s of gold) and mean reward R (Eq. 1; no timing term for QT4-2/3).

**Steps.**
1. **Baseline.** Zero-shot: 0, 2 and 0 successes. 102 of 150 episodes end in a model-output format error.
2. **SFT.** 398 verified expert episodes (programmatic recipes per device type, replayed through the real ReAct agent with paraphrased thoughts, optional exploratory calls and shuffled goal order). LoRA r=32, 1 epoch, lr 1.5e-4, final NLL 0.014.
3. **GRPO.** From the SFT model: 4 iterations of 24 fresh QT4-1 episodes x 8 rollouts at T=1, Eq. 1 reward, group-normalised advantages, PPO clipping (0.2 / 0.28), KL (k3, beta 0.02) to the SFT reference, token-level loss, +-0.5 credit on `schedule_workflow` turns, dev-based checkpoint selection (40 held-out episodes; iteration 1 won).

| Model | QT4-1 S / St / R | QT4-2 S / St / R | QT4-3 S / St / R |
|---|---|---|---|
| Qwen3-4B ReAct | 0 / 0 / .035 | 2 / 0 / .092 | 0 / 0 / .023 |
| Qwen3-4B SFT | **41** / 37 / 1.296 | 31 / 0 / .988 | 0 / 0 / .233 |
| Qwen3-4B SFT + GRPO | **41** / 35 / 1.294 | 32 / 0 / 1.031 | 0 / 0 / .233 |

**Reading the results.**
- SFT on expert traces is a large gain on the training task (41/50, 95% CI about 69-90%).
- GRPO is a tie with SFT (within noise); mean KL to the reference was 7e-4 and the clip fraction below 0.2%, so the policy barely moved. Training rollout success rose from 64% to 80% but greedy dev success stayed at 34-35 of 40.
- QT4-2 successes are mostly the evaluator loophole: the model applies the QT4-1 template ("N minutes from now") to "20 minutes after the dishwasher finishes", schedules at the wrong time (St = 0) and persistent goals still pass when fired early. QT4-3 is 0.
- Why RL did not help: the SFT policy is near the ceiling on its training task, and the missing skill on QT4-2/3 (reading a running device's remaining time) never shows up in rollouts, so there is nothing for GRPO to reinforce.
- Llama-3.2-3B was skipped. Earlier 1.7B notes above are kept for history.

## Hyperparameters and how they were chosen (Phase 2, Qwen3-4B)
**Evaluation protocol (all rows).** ReAct prompt, greedy decoding, thinking off, <=1024 output tokens per step, 20 steps, vLLM bf16 (max-model-len 16384), 50 benchmark episodes per split.

**SFT on expert traces** (`scripts/train_seq.py`, `scripts/sft4b_chain.sh`): LoRA r=32, alpha 64, all attention and MLP projections; 1 epoch over 398 whole episodes (99 optimizer steps, gradient accumulation 4); lr 1.5e-4; max length 14000; loss on assistant turns after the task prompt only (assistant turns prefixed with an empty think block). Final NLL 0.014.

**GRPO** (`scripts/rl4b_loop.sh`, `scripts/build_rl4b.py`, `scripts/grpo_train.py`): G=8 rollouts at T=1.0 for 24 fresh QT4-1 episodes per iteration (pool seeds 2101+); reward = Eq. 1; group-normalised advantages clipped to +-3; groups with zero reward variance and infrastructure failures dropped; PPO clip 0.2 / 0.28 (asymmetric); KL (k3) to the SFT model, beta 0.02; token-level loss normalisation; extra +-0.5 advantage on the `schedule_workflow` turn by whether its goal was met; lr 1e-5; 1 epoch per iteration, gradient accumulation 8, at most 120 sequences per iteration; 4 iterations; checkpoint selected on 40 dev episodes (QT4-1 seeds 3001-3040), iteration 1 won.

**Light-SFT study (in progress).** SFT on a random 32 / 64 / 128 of the expert episodes (1 epoch, lr 1.5e-4) to leave RL room to improve. 20-episode dev success: 0 / 0 / 2. The 128-episode model scores 8/50 on the QT4-1 benchmark. GRPO from it: iterations 1-2 with lr 3e-5 (15 optimizer steps each; dev 9/40 -> 10/40), then lr 8e-5 with all 192 rollout sequences per iteration. Results are not final.

**QT4-2/3 probe.** 80 rollouts per type from the SFT policy (T=1) on 20 generated episodes: no rollout called a state-reading tool; QT4-2 success 45/80 with 0 strict-timing successes, QT4-3 0/80. RL on QT4-2/3 was therefore not run.

**How the values were chosen, and what the benchmark influenced.**
- The 4B SFT and GRPO hyperparameters above were set before any 4B benchmark result and were not tuned (standard LoRA and DAPO-style values; one run each).
- Checkpoint selection and the light-SFT calibration used dev episodes (seeds 3001+), never the benchmark. The later light-SFT RL changes (lr 3e-5 -> 8e-5, using all rollouts) were made from dev scores and KL statistics.
- The benchmark did influence: (1) the expert recipes' command mappings (`CurrentLevel` -> `MoveToLevel`, `TemperatureSetpoint` -> `SetTemperature`, TV `On` + `Play`), which I found from failures of a 1.7B model on benchmark seeds 1-50; no benchmark episode was used for training (checked: 0 query or seed overlap with any training file); (2) the 1.7B-phase method comparisons (no dev set then); (3) the evaluation protocol (1024-token step cap, thinking off) after an uncapped baseline stalled; it is applied to every model.
- Clean estimate: the SFT policy scores 33/40 (82%) on dev, the same as 41/50 (82%) on the benchmark.
