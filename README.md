# SimuHome: RL from Simulator Feedback (qt4-1)

## Question
Can RL feedback from the simulator fix failures that SFT cannot, for small (1-2B) agents on **qt4-1** (multi-step timed scheduling)?

## What we run
- **Model:** Qwen3-1.7B (thinking off), served locally with vLLM on one L4.
- **Agents:** ReAct (trained and evaluated) and HiAgent (base only so far).
- **Test set:** qt4-1 feasible and infeasible, benchmark seeds 1-50, greedy decoding, official scoring.
- **Scoring:** feasible is programmatic (required calls + device-state asserts at goal ticks). Infeasible uses a 3-judge panel (`gpt-oss-120b` via Fireworks, not the paper's judge).
- **Train data:** 298 generated qt4-1 feasible episodes (seeds 1001-1300, disjoint from the benchmark).
- **SFT data:** ReAct traces from a teacher (gpt-oss-120b), 5 sampling passes, kept only if the episode passed and every response was valid. v1 = 50 episodes (passes C-D-E), v2 = 122 records / 66 unique episodes (all passes). Teacher pass rate is only 9-13%.
- **GRPO-style update (not full GRPO):** 8 rollouts per episode at T=1.0 on 48 episodes; GRPO's group-normalised advantage (r - mean) / std per episode, applied to every assistant turn of the rollout. The update itself is plain REINFORCE on mean token log-prob (LoRA r=32): no PPO ratio/clipping, no KL term, and 80 minibatch steps on one batch of rollouts, so it drifts off-policy. Variants: `NEG_SCALE` damps negative advantages; RFT trains on successes only.
- **GRPO reward:** 1 if the episode passes; otherwise 0.3 x fraction of goals met, minus 0.1 for a format error; -0.2 if the agent stalls (never calls `finish`) or overflows the context; simulator errors are dropped.

## Results (success rate, seeds 1-50, one run each)
| Condition | ReAct feasible | ReAct infeasible | HiAgent feasible | HiAgent infeasible |
|---|---|---|---|---|
| Base Qwen3-1.7B | 0/50 (0%) | 0/50 | 0/50 | 0/50 |
| SFT v1 (50 teacher episodes, 4 epochs) | **11/50 (22.0%)** | 0/50 | not run | not run |
| SFT-more (v2, 122 records, 3 epochs) | pending | pending | not run | not run |
| GRPO-style v1 from SFT (buggy reward, 2 updates) | 0/50 (collapsed) | 0/50 | not run | not run |
| GRPO-style v2 from SFT (fixed reward, 1 update) | pending | pending | not run | not run |
| GRPO-style only (from base) | not run | not run | not run | not run |

Base failures (ReAct feasible): 29 format errors, 11 goals not met, 10 simulator/context errors. SFT removes most format errors; 39 of 50 still miss timing or parameters (71 of 151 goals met).
SFT does not help infeasible because it only saw feasible traces.

## Debugging notes
1. **GRPO v1 collapsed to 0/50.** The policy loops on lookup tools (`get_workflow_list`, `get_environment_control_rules`) and never schedules or calls `finish`. Cause: `build_rl.py` dropped rollouts that ended with "explicit finish action required" as infrastructure errors, so stalling was never penalised while finishing with wrong goals was. Also lr 5e-5 with negative advantages and no KL is aggressive. Fixed: stall/overflow now reward -0.2, lr 2e-5.
2. **HiAgent base:** 47/50 feasible and 44/50 infeasible end in "Evaluation Runtime Error". Not investigated yet; could be a harness issue rather than model skill.
3. **Slow scoring:** failed goals are checked at every tick in a 600-tick window. Rollouts and teacher passes use `EVAL_CHECKPOINT_STRIDE=50` (stricter, never looser); the reported benchmark numbers use stride 1.
4. **Overlap:** SFT teacher episodes come from the same 298 train seeds that GRPO rollouts use, so train-rollout success is inflated. The benchmark seeds are never used for training.
5. **Noise:** 50 episodes and one seed per cell; 22% has roughly a 12-36% 95% interval.

## Next steps
- Finish SFT-more and GRPO v2 evaluation; this is the comparison that answers the research question.
- Add a KL term or PPO-style clipping, and several GRPO iterations with fresh episodes; compare against SFT-more at equal compute.
- GRPO from the base model for the "RL only" row (needs shaping reward since base success is 0%).
- Reward for infeasible cases (explain the conflict) using the judge; or train only on feasible and report separately.
- Debug HiAgent evaluation errors, then train/evaluate HiAgent.
- More and cleaner teacher data (best-of-N with a stronger teacher); try Qwen3-4B; repeat with 3 seeds.

## Setup notes
- `uv sync`; evaluation: `uv run simuhome eval-start --spec <spec>.yaml` (starts its own simulator).
- Scripts: `specs/run_policy.sh` (rollouts/eval), `scripts/build_sft.py`, `scripts/build_rl.py`, `scripts/train_seq.py` (multi-turn LoRA, advantage-weighted), `scripts/grpo_loop.sh`, `scripts/summarize.py`.
- Secrets in `.env` (git-ignored): `FIREWORKS_API_KEY`, `EMBEDDING_*`. Cluster-doc embeddings use Fireworks `qwen3-embedding-8b` (index in `data/vector_db/matter_index_custom/`).
- vLLM on the L4 needs `ninja` and `VLLM_USE_FLASHINFER_SAMPLER=0`.
- Provider env knobs: `LLM_SEED`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_REASONING_EFFORT`, `LLM_TRACE_FILE`.
