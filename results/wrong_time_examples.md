# Successes that ran at the wrong time

The SimuHome evaluator checks device state only in a +-30 s window around the gold time, so a persistent goal (e.g. "power on") is also satisfied by an action that fired much earlier. *Strict* success additionally requires every scheduled start within 60 s of the gold time.

| Model | Split | Benchmark successes | of which strict | counted as success but wrong time |
|---|---|---|---|---|
| Base Qwen3-4B | QT4-1 | 0 | 0 | 0 |
| Base Qwen3-4B | QT4-2 | 2 | 0 | 2 |
| Base Qwen3-4B | QT4-3 | 0 | 0 | 0 |
| SFT (paper recipe) | QT4-1 | 12 | 10 | 2 |
| SFT (paper recipe) | QT4-2 | 9 | 0 | 9 |
| SFT (paper recipe) | QT4-3 | 0 | 0 | 0 |
| GRPO A outcome-only, replicate 1 | QT4-1 | 11 | 8 | 3 |

## Worked example (QT4-2, SFT, seed 48)

> I am finishing dinner and will sort the plates. 27 minutes after the dishwasher 1 in the kitchen finishes, power on AC 1 in the kitchen to cooling and set fan to 70 percent and power on light 1 in the office.

- The anchor event (`kitchen_dishwasher_1`) finishes at minute 89; the goal is 27 minutes after it, so the gold time is **minute 116**.
- The agent scheduled the actions for **minute 27** (89 minutes early).
- The benchmark still scored it **success (score = 1)** because the target devices stay on once switched on, so the state checked at the gold time was already correct.
- Strict timing success: **fail**.
