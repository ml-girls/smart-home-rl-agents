# rl/

| File | What it does |
|---|---|
| `reward.py` | Partial-credit reward for QT4 feasible episodes, computed from a SimuHome eval run. Draft weights. |
| `toy_grpo.py` | Single-turn GRPO sanity check (MLX + LoRA): predict the absolute start time of each requested action. |

## reward.py

```
R = r_succ + ALPHA * (W_REQ*r_req + W_VALID*r_valid + W_GOAL*r_goal + W_TIME*r_time)
```

ALPHA = 0.5, weights 0.1 / 0.1 / 0.4 / 0.4, so any full success outranks any partial attempt.

- `r_succ`: SimuHome evaluator score == 1.
- `r_req`: fraction of required actions invoked. `r_valid`: fraction of turns that parsed as a tool call. `r_goal`: fraction of goals whose device state was right in the goal window.
- `r_time` (QT4-1 only): per goal, `exp(-max(0, |t_sched - t_goal| - tol) / sigma)` with `sigma = max(120 s, 0.2 × goal offset from base_time)`. Workflow steps are read from `steps` or `tool_call` (the key the one-shot demo uses). Unparseable start times score 0.
- QT4-2 and other query types: goals are relative to an anchor event, so `r_time` is omitted (`None`) and the other three weights are rescaled to the same total.
- Episodes with no logged trajectory (crash after 3 invalid outputs, or SimuHome score -1 for hitting max steps without `finish`) get R = 0.

```bash
cd SimuHome-main
uv run python ../smart-home-rl-agents/rl/reward.py experiments/<run> --episodes data/benchmark
```

Prints per model: n, distinct R values, nonzero count, stdev, and component means (useful to check the reward actually spreads within a GRPO group).

## toy_grpo.py

One on-policy step per batch (PPO ratio = 1, no clipping effect, no KL). Reward per goal uses a fixed 120 s scale. Runs on the MLX venv, not under `uv`:

```bash
sft/.venv/bin/python smart-home-rl-agents/rl/toy_grpo.py \
  --episodes SimuHome-main/data/train/train_qt4-1_feasible_v2_clean/episodes \
  --out sft/v2/grpo_toy_qwen3-4b --steps 60 --prompts-per-step 2 --group 6
```
