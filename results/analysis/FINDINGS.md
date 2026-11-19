# Analysis findings (unified setup: Qwen3-4B bf16, vLLM, greedy, official evaluator)

Generated 2026-11-19 from Preetika's pushed per-episode results (`results/episodes/`), with
`scripts/timing_audit.py`, `scripts/failure_taxonomy.py`, `scripts/paired_stats.py`, `scripts/reward_v2.py`, `scripts/plot_timing.py`.
Runs: `pbase` = zero-shot base model, `psft4t` = teacher-only SFT, benchmark 50 feasible episodes per split.

## 1. Benchmark: success (S) next to strict-timing success (St)

| Model | QT4-1 S / St | QT4-2 S / St | QT4-3 S / St | Loophole passes (S, not St) |
|---|---|---|---|---|
| Zero-shot base | 0 / 0 | 2 / 0 | 0 / 0 | QT4-2: 2 |
| SFT (teacher-only) | 12 / 10 | **9 / 0** | 0 / 0 | QT4-1: 2, QT4-2: **9 (all early)** |

- Every SFT "success" on QT4-2 ran at the wrong time. Signed errors of those 9 episodes range from 1.5 to 89 minutes early (median about 44 minutes early).
- Median absolute timing error of scheduled goals, SFT: QT4-1 0.0 min, QT4-2 31.1 min, QT4-3 58.6 min.
- The two QT4-1 loophole passes are 10 minutes early on the last goal of a chained sequence.

### Worked example (SFT, QT4-2 benchmark seed 48)
Query: "I am finishing dinner and will sort the plates. 27 minutes after the dishwasher 1 in the kitchen finishes, power on AC 1 in the kitchen to cooling and set fan to 70 percent and power on light 1 in the office."
- Query issued 17:20; the dishwasher finishes at 18:49; gold time 19:16 (±30 s check window).
- The agent called `get_rooms`, `get_room_devices`, `get_environment_control_rules`, `get_room_devices`, then scheduled both actions for **17:47** ("27 minutes from now"). It never read the dishwasher's state.
- The evaluator only checks device state inside 19:16 ± 30 s. The AC and the light were switched on at 17:47 and are still on, so the episode is **scored a success although the actions ran 89 minutes early**.
- Figure: `results/analysis/example_sft_seed48.png` (report: `report_final/figs/example_sft_seed48.pdf`).

## 2. Significance (exact McNemar, paired on the same episodes; bootstrap 95% CI of the difference)

Benchmark, base vs SFT:

| Split | S: base → SFT | p | St: base → SFT | p |
|---|---|---|---|---|
| QT4-1 | 0 → 12 | <0.001 | 0 → 10 | 0.002 |
| QT4-2 | 2 → 9 | 0.065 | 0 → 0 | 1.0 |
| QT4-3 | 0 → 0 | 1.0 | 0 → 0 | 1.0 |

SFT's QT4-1 gain is real; its QT4-2 "gain" is not significant and disappears entirely under strict timing.

Dev (80 QT4-1 episodes, success only; dev episode files are not in the repo, so strict cannot be recomputed per episode), each run vs SFT (12/80):

| Run | S | only SFT / only run | diff (95% CI) | p |
|---|---|---|---|---|
| R0 binary | 15 | 2 / 5 | +3.8% [−2.5, +10.0] | 0.45 |
| R1 Eq. 1 | 13 | 2 / 3 | +1.3% [−3.7, +6.2] | 1.0 |
| R4 clip-higher | 15 | 1 / 4 | +3.8% [−1.3, +8.7] | 0.38 |
| R8 positive boost | 16 | 2 / 6 | +5.0% [−1.3, +12.5] | 0.29 |
| R11 movement pilot | 13 | 1 / 2 | +1.3% | 1.0 |
| Arm A, iteration 1 | 18 | 1 / 7 | +7.5% [+1.3, +15.0] | **0.070** |
| Arm A, iteration 2 | 12 | 3 / 3 | 0 | 1.0 |
| Arm A, iteration 3 | 18 | 4 / 10 | +7.5% [−1.3, +16.3] | 0.18 |
| R1 Eq. 1 vs R0 binary | 13 vs 15 | 4 / 2 | −2.5% | 0.69 |

No Stage-1 recipe and no arm-A iteration differs significantly from SFT at α = 0.05. Arm A iteration 1 is the closest (p = 0.07), and dev also picked that iteration, which biases it upward.

## 3. Failure breakdown (benchmark; one category per episode)

| Model | Split | success | format error | no finish | missed device | early | late | right time, wrong action | anchor read |
|---|---|---|---|---|---|---|---|---|---|
| base | QT4-1 | 0 | 36 | 4 | 0 | 8 | 0 | 0 | – |
| base | QT4-2 | 2 | 30 | 4 | 4 | 5 | 0 | 5 | 1/50 |
| base | QT4-3 | 0 | 27 | 17 | 1 | 0 | 1 | 0 | 4/50 |
| SFT | QT4-1 | 12 | 8 | 2 | 2 | 6 | 2 | **18** | – |
| SFT | QT4-2 | 9 | 5 | 14 | 1 | **19** | 2 | 0 | **1/50** |
| SFT | QT4-3 | 0 | 19 | 23 | 0 | 8 | 0 | 0 | 1/50 |

(gave up / no schedule are 0–3 everywhere and omitted.)

- **Base model:** mostly cannot produce valid tool calls (format errors 27–36 per split).
- **SFT fixes the format** on QT4-1 (36 → 8). Its dominant QT4-1 failure becomes "right time, wrong action" (18/38 failures): the workflow fires on time but a command, argument name or value is wrong, or the workflow fails silently at execution (the scheduler accepts it and only fails later).
- **On QT4-2, SFT reads the triggering appliance's state in only 1 of 50 episodes.** It reuses the QT4-1 "N minutes from now" template, so 19 failures fire early, and the 9 successes are early too.
- **QT4-3** fails through format errors and no-finish (long coordinated episodes), so timing is rarely even reached.

Figure: `results/analysis/failures_bench.png`.

### 3a. What "right time, wrong action" is (SFT, QT4-1)
Unsatisfied targets in the 18 right-time-wrong-action episodes, by device type: freezer 10 (of 12 freezer targets in the split), dimmable light 4, refrigerator 3, heat pump 3, window covering 3, air conditioner 2, air purifier 2, on/off light 2.
- **Freezer / refrigerator:** the model writes `TemperatureControl.TemperatureSetpoint` directly (`write_attribute`), or uses the `Thermostat` cluster. In the simulator `TemperatureSetpoint` is read-only (`src/simulator/domain/clusters/temperature_control.py`, `readonly_attributes`); the setpoint can only be changed with the `SetTemperature` command. `schedule_workflow` accepts the workflow, so the error only surfaces when the workflow executes and is never shown to the agent: the timing is right and the goal still fails.
- This is the same class of silent API-convention error found in the teacher data earlier in the project. Neither SFT on 122 teacher traces nor outcome reward fixes it, because the agent never observes the failure. Validating workflow arguments at scheduling time, or surfacing `get_workflow_status` errors, would turn it into a learnable signal.

### 3b. Difficulty breakdown (SFT, benchmark)
- QT4-1 by number of goals: 1 goal 1/3, 2 goals 1/7, 3 goals 6/26, 4 goals 4/14 (strict 1, 1, 5, 3). No clear trend; failures are dominated by device-API errors, not by sequence length.
- QT4-1 literal-reading validity (`scripts/validate_qt41.py`): 47 of the 50 benchmark episodes read unambiguously (S 12, St 10); the 3 ambiguous ones are all failures. The benchmark is much cleaner than the generated training episodes (about half ambiguous).
- QT4-2 has one goal per episode, so its failures are about *when* (anchor appliance), not *how many*.

## 4. Reward v2 vs Eq. 1 on the same benchmark episodes (mean reward per outcome)

| Model | Split | Outcome | n | Eq. 1 | v2 |
|---|---|---|---|---|---|
| SFT | QT4-1 | on-time success | 10 | 1.500 | **2.000** |
| SFT | QT4-1 | loophole success | 2 | 1.463 | 1.445 |
| SFT | QT4-2 | loophole success | 9 | **1.500** | 1.320 |
| SFT | QT4-2 | failure | 41 | 0.111 | 0.078 |
| base | QT4-2 | loophole success | 2 | 1.496 | 1.298 |

- Eq. 1 gives a QT4-2 loophole success the full 1.5, the same as a perfect episode. v2 keeps on-time successes at 2.0 and puts loophole successes 0.5–0.7 lower.
- Limitation: the offline group comparison on a rollout pool (`reward_v2.py groups`) could not be run, because the rollout pools (`ppool*`) were not pushed.

## 5. Caveats
- Single seed per run; 50-episode benchmark and 80-episode dev cannot resolve differences of a few episodes.
- Dev runs use evaluator stride 50, the benchmark uses stride 1.
- The arm A benchmark was interrupted, so there is no test-set RL number yet; arms B and C were not run.
