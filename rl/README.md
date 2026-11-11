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

Given the current time and a QT4-1 request, the model outputs the absolute start time of each requested action as a JSON list. Reward per goal is `exp(-max(0, |err| - tol) / 120 s)`, averaged; 0 if the output is not a JSON list. The last 50 episodes (`--n-eval`) are held out and scored greedily.

One on-policy step per batch (PPO ratio = 1, so clipping has no effect). Advantages are group-normalised rewards; groups whose rewards all tie are skipped (no signal). Optional per-token KL to the base policy (`--beta`, k3 estimator; the base policy is the same model with LoRA scale set to 0, so no second copy is loaded). Gradients are accumulated one sequence at a time under an MLX memory cap (`--mem-gb`, default 9) because a batched backward pass froze a 16 GB Mac. `--eval-every N` runs the held-out eval every N steps and keeps the best adapter as `adapters_best.safetensors`.

Runs on the MLX venv, not under `uv`. Recommended settings (run 2, the best so far):

```bash
sft/.venv/bin/python smart-home-rl-agents/rl/toy_grpo.py \
  --episodes SimuHome-main/data/train/train_qt4-1_feasible_v2_clean/episodes \
  --out sft/v2/grpo_toy2_qwen3-4b --steps 60 --prompts-per-step 2 --group 6 \
  --lr 2e-6 --beta 0.04 --eval-every 20
```

Stop Ollama models first (`ollama ps`, `ollama stop <name>`); sharing GPU memory with them caused a kernel panic. ~2 min per step on an M4 MacBook (16 GB).

Results (per-step logs in `results/grpo_toy/run*_metrics.jsonl`): lr 2e-5 without KL collapsed (held-out R .265 → .119); lr 2e-6 is stable with or without KL (.314 with β = 0.04, .304 without); 5e-6 with KL is noisy (.269). See the README results table.
