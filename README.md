# SimuHome: RL from Simulator Feedback (qt4-1)

## Question
Can RL feedback from the simulator fix failures that SFT cannot, for small (1-2B) agents on **qt4-1** (multi-step timed scheduling)?

## What we run
- **Model:** Qwen3-1.7B (thinking off), served locally with vLLM.
- **Agents:** ReAct and HiAgent (`src/agents/strategies/`).
- **Task:** qt4-1 feasible and infeasible, benchmark seeds 1-50 (test only).
- **Scoring:** feasible is programmatic (required tool calls + device-state asserts at goal ticks). Infeasible uses a 3-judge panel (`gpt-oss-120b` via Fireworks).
- **Conditions:**
  1. Base
  2. SFT on filtered teacher traces (Fireworks)
  3. SFT-more (compute-matched control)
  4. GRPO only
  5. SFT + GRPO
- **GRPO reward:** 1 if required calls are made and all goal states hold, plus small shaping terms (valid JSON, step/time-call penalties). Train on generated seeds disjoint from the benchmark.

## Preliminary results (success rate, qt4-1, seeds 1-50)
| Condition | ReAct feasible | ReAct infeasible | HiAgent feasible | HiAgent infeasible |
|---|---|---|---|---|
| Base Qwen3-1.7B | - | - | - | - |
| SFT | - | - | - | - |
| SFT-more | - | - | - | - |
| GRPO only | - | - | - | - |
| SFT + GRPO | - | - | - | - |

Pilot (ReAct base, feasible, seeds 1-3): 0/3. Failures were invalid nested `action_input` JSON, skipped `get_current_time`, and invented device IDs.

## Setup notes
- `uv sync`; the simulator is started by `uv run simuhome eval-start --spec <spec>.yaml`.
- Specs are in `specs/`. Secrets go in `.env` (git-ignored): `FIREWORKS_API_KEY` and `EMBEDDING_*`.
- `get_cluster_doc` embeddings use Fireworks `qwen3-embedding-8b` when `EMBEDDING_API_BASE` is set (index in `data/vector_db/matter_index_custom/`).
- vLLM needs `ninja` installed and `VLLM_USE_FLASHINFER_SAMPLER=0` on the L4.
