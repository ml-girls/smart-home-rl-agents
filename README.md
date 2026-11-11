# SimuHome: RL from Simulator Feedback (qt4-1)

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
| SFT-more (122 teacher records) | running | - | - |
| SFT on expert traces (298 train episodes, all device types) | next | - | - |
| Expert-SFT + GRPO-style | next | - | - |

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
