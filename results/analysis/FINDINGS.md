# Analysis findings (unified setup: Qwen3-4B bf16, vLLM, greedy, official evaluator)

Generated 2026-11-19 from Preetika's pushed per-episode results (`results/episodes/`), with
`scripts/timing_audit.py`, `scripts/analysis/failure_taxonomy.py`, `scripts/analysis/paired_stats.py`, `scripts/reward_v2.py`, `scripts/analysis/plot_timing.py`.
Runs: `pbase` = zero-shot base model, `psft4t` = teacher-only SFT, benchmark 50 feasible episodes per split. Reward labels: `bin` = outcome-only, Eq. 1 / `eq1` = partial credit, `v2` = timing-aware, `v2g` = early-gated; "arm A" = the Stage 2 on-policy GRPO run (see `docs/method.md`).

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
- Figure: `results/analysis/example_sft_seed48.png`.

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
| Stage 2, iteration 1 | 18 | 1 / 7 | +7.5% [+1.3, +15.0] | **0.070** |
| Stage 2, iteration 2 | 12 | 3 / 3 | 0 | 1.0 |
| Stage 2, iteration 3 | 18 | 4 / 10 | +7.5% [−1.3, +16.3] | 0.18 |
| R1 Eq. 1 vs R0 binary | 13 vs 15 | 4 / 2 | −2.5% | 0.69 |

No Stage-1 recipe and no Stage 2 iteration differs significantly from SFT at α = 0.05. Stage 2 iteration 1 is the closest (p = 0.07), and dev also picked that iteration, which biases it upward.

## 3. Failure breakdown (benchmark; one category per episode)

| Model | Split | success | format error | no finish | missed device | early | late | right time, wrong action | anchor read |
|---|---|---|---|---|---|---|---|---|---|
| base | QT4-1 | 0 | 36 | 4 | 0 | 8 | 0 | 0 | – |
| base | QT4-2 | 2 | 30 | 4 | 4 | 5 | 0 | 5 | 15/50 |
| base | QT4-3 | 0 | 27 | 17 | 1 | 0 | 1 | 0 | 4/50 |
| SFT | QT4-1 | 12 | 8 | 2 | 2 | 6 | 2 | **18** | – |
| SFT | QT4-2 | 9 | 5 | 14 | 1 | **19** | 2 | 0 | 19/50 |
| SFT | QT4-3 | 0 | 19 | 23 | 0 | 8 | 0 | 0 | 8/50 |

(gave up / no schedule are 0–3 everywhere and omitted. Anchor read counts `get_attribute`, `get_all_attributes` or `get_device_structure` on the anchor appliance, `get_room_states` of its room, or `get_home_state`; an earlier version missed `get_device_structure`, which returns the appliance's live countdown, and undercounted reads as 1/50.)

- **Base model:** mostly cannot produce valid tool calls (format errors 27–36 per split).
- **SFT fixes the format** on QT4-1 (36 → 8). Its dominant QT4-1 failure becomes "right time, wrong action" (18/38 failures): the workflow fires on time but a command, argument name or value is wrong, or the workflow fails silently at execution (the scheduler accepts it and only fails later).
- **On QT4-2, SFT reads the triggering appliance in 19 of 50 episodes but reasons about its finish time in only 10, and schedules on time in 1.** It mostly reuses the QT4-1 "N minutes from now" template, so 19 failures fire early, and the 9 successes are early too. Reading helps when it happens: SFT's worst-goal error is 17 min with a read and 55 min without. The zero-shot base model, when it manages to schedule at all, is on time in 7 of 14 episodes (SFT: 1 of 31), so SFT on QT4-1 traces made scheduling reliable but taught the wrong timing template (`scripts/analysis/stage3_bench.py`).
- **QT4-3** fails through format errors and no-finish (long coordinated episodes), so timing is rarely even reached.

Figure: `results/analysis/failures_bench.png`.

### 3a. What "right time, wrong action" is (SFT, QT4-1)
Unsatisfied targets in the 18 right-time-wrong-action episodes, by device type: freezer 10 (of 12 freezer targets in the split), dimmable light 4, refrigerator 3, heat pump 3, window covering 3, air conditioner 2, air purifier 2, on/off light 2.
- **Freezer / refrigerator:** the model writes `TemperatureControl.TemperatureSetpoint` directly (`write_attribute`), or uses the `Thermostat` cluster. In the simulator `TemperatureSetpoint` is read-only (`src/simulator/domain/clusters/temperature_control.py`, `readonly_attributes`); the setpoint can only be changed with the `SetTemperature` command. `schedule_workflow` accepts the workflow, so the error only surfaces when the workflow executes and is never shown to the agent: the timing is right and the goal still fails.
- This is the same class of silent API-convention error found in the teacher data earlier in the project. Neither SFT on 122 teacher traces nor outcome reward fixes it, because the agent never observes the failure. Validating workflow arguments at scheduling time, or surfacing `get_workflow_status` errors, would turn it into a learnable signal.

### 3b. Difficulty breakdown (SFT, benchmark)
- QT4-1 by number of goals: 1 goal 1/3, 2 goals 1/7, 3 goals 6/26, 4 goals 4/14 (strict 1, 1, 5, 3). No clear trend; failures are dominated by device-API errors, not by sequence length.
- QT4-1 literal-reading validity (`scripts/analysis/validate_qt41.py`): 47 of the 50 benchmark episodes read unambiguously (S 12, St 10); the 3 ambiguous ones are all failures. The benchmark is much cleaner than the generated training episodes (about half ambiguous).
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
- The comparison on a real training rollout pool, rather than on benchmark episodes, is in the Stage 3 section below (`scripts/analysis/stage3_mechanism.py`).

## 5. Oracle upper bound: expert-trace SFT and the gap to teacher SFT

The earlier SFT-expert model (same setup: Qwen3-4B bf16, vLLM, greedy, official scoring; `results/metrics_sft4b.json`) was trained on 398 programmatic trajectories built from the gold annotation of training episodes, using four hand-written device rules: dimmer levels via `MoveToLevel`, freezer/fridge setpoints via `SetTemperature`, TVs `On` before playback, other attributes written directly. The rules were identified by inspecting a model's failures on benchmark QT4-1 seeds 1–50, so this run is **not** a valid test-set result. We keep it only as an oracle upper bound.

| Model | QT4-1 S / St | QT4-2 S / St | QT4-3 S / St |
|---|---|---|---|
| SFT, teacher traces (main result) | 12 / 10 | 9 / 0 | 0 / 0 |
| SFT-expert (oracle, not comparable) | 41 / 37 | 31 / 0 | 0 / 0 |

What the gap is made of (teacher SFT, QT4-1 benchmark):
- 21 of 50 episodes involve a rule device (freezer, refrigerator, dimmable light, TV). Teacher SFT solves **1 of those 21**, versus **11 of the other 29**.
- 18 of its 38 failures include a failed goal on a rule device (section 3a: freezer/fridge setpoints written to the read-only `TemperatureSetpoint` or through the wrong `Thermostat` cluster instead of `SetTemperature`).
- Solving the rule-device episodes at the non-rule rate (11/29 ≈ 38%) would give about 19/50, still well below 41: the rest of the gap comes from the expert's larger and cleaner data (398 verified oracle trajectories vs 122 teacher traces covering 66 queries).
- Even the oracle has QT4-2 strict success 0: its 31 QT4-2 "successes" are all early-firing loophole passes, and it solves nothing on QT4-3. Knowing the device API fixes *how* to act, not *when* (event anchors) or multi-device coordination.

## 6. Caveats
- Single seed per run; 50-episode benchmark and 80-episode dev cannot resolve differences of a few episodes.
- Dev runs use evaluator stride 50, the benchmark uses stride 1.
- The Stage 2 model's benchmark results are in section 8 and in `docs/results.md`; a separately trained partial-credit model was not run.

## 7. Offline reward comparison: binary vs Eq. 1 vs v2 on the benchmark episodes

`scripts/analysis/reward_offline.py` (outputs `results/analysis/reward_offline_{episodes.csv,summary.md}`). It scores the existing SFT (teacher-only) benchmark episodes under each reward. No new rollouts. Eq. 1 is the training default (RTIME off, so there is no time term on QT4-2/3). Signal density = share of 10,000 bootstrap groups of G = 8 episodes from the same split whose reward variance is nonzero (sd ≥ 1e-3, the GRPO "informative group" test in `build_rl_recipe.py`).

| Split | Reward | Mean | On-time success | Loophole success | Failure | Spearman / AUC vs St | Informative groups |
|---|---|---|---|---|---|---|---|
| QT4-1 | bin | 0.240 | 1.000 (10) | 1.000 (2) | 0.000 (38) | 0.89 / 0.975 | 88.5% |
| QT4-1 | Eq. 1 | 0.557 | 1.500 | 1.463 | 0.261 | 0.70 / 1.000 | 100% |
| QT4-1 | v2 | 0.648 | 2.000 | 1.445 | 0.250 | 0.70 / 1.000 | 100% |
| QT4-2 | bin | 0.180 | – | 1.000 (9) | 0.000 (41) | n/a (St = 0) | 79.4% |
| QT4-2 | Eq. 1 | 0.361 | – | **1.500** | 0.111 | n/a | 99.9% |
| QT4-2 | v2 | 0.301 | – | 1.320 | 0.078 | n/a | 100% |
| QT4-3 | bin | 0.000 | – | – | 0.000 (50) | n/a | **0%** |
| QT4-3 | Eq. 1 | 0.047 | – | – | 0.047 | n/a | 74.8% |
| QT4-3 | v2 | 0.021 | – | – | 0.021 | n/a | 64.6% |
| all | bin | 0.140 | 1.000 (10) | 1.000 (11) | 0.000 (129) | 0.66 / 0.961 | – |
| all | Eq. 1 | 0.321 | 1.500 | 1.493 | 0.130 | 0.43 / 0.965 | – |
| all | v2 | 0.323 | 2.000 | 1.343 | 0.107 | 0.46 / **1.000** | – |

- **Loophole.** Binary and Eq. 1 pay a loophole success (S = 1, St = 0) the same as an on-time success: 1.000 vs 1.000, and 1.493 vs 1.500 pooled. On QT4-2 Eq. 1 gives each of the 9 early-firing successes the full 1.5. v2 is the only reward that ranks every on-time success above every loophole success and every failure (AUC vs St = 1.000 on all 150 episodes; Eq. 1 0.965, binary 0.961). On v2, loophole successes get 1.30–1.46 and on-time successes 2.0.
- **Spearman with binary St is a weak metric.** St is binary, and a continuous reward is penalised for spreading its failures, so binary S scores the highest ρ (0.89 on QT4-1) even though it cannot tell loophole from on-time. The AUC column is the clean ordering test.
- **Signal density.** Binary reward gives a gradient in 88% (QT4-1) and 79% (QT4-2) of SFT-like groups, and in **0%** on QT4-3, where SFT never succeeds. Base-model groups are 0% / 27% / 0%. Eq. 1 and v2 give a nonzero-variance group almost always (≥ 99.9% on QT4-1/2, 65–75% on QT4-3, 82–85% for the base model). On QT4-3, all of that variance comes from partial credit among failures. It is denser, but it is not evidence of a better direction.
- **Caveats.** The benchmark is decoded greedily, with one rollout per prompt. The bootstrap groups therefore mix prompts, and they estimate how often a group *could* be informative given each split's outcome distribution, not the on-policy within-prompt variance that GRPO sees (the Stage-1 logs report binary 4/15 vs Eq. 1 14/15 informative groups). The `rr` reruns are infrastructure retries and are deduplicated, not extra samples. Dev runs (`pscr_*`, `s2A1dev*`) cannot be rescored, because `data/dev` episode files are not in the repo. n = 50 per split, and there are only 10 on-time and 11 loophole successes in total.

## Stage 3: controlled reward comparison on QT4-2 (Babel, bf16)

One pool of 192 SFT rollouts on the 24 `data/train_q2` episodes, scored as outcome-only (`bin`), timing-aware (`v2`) and early-gated (`v2g`); one GRPO update per reward from SFT; QT4-2 benchmark (`scripts/analysis/stage3_bench.py`, output `results/analysis/stage3_summary.txt`; mechanism: `scripts/analysis/stage3_mechanism.py`).

| Run | S | St | on time (any outcome) | anchor read | read + reasoned | R̄ Eq. 1 |
|---|---|---|---|---|---|---|
| SFT | 9 | 0 | 1 | 19 | 10 | .361 |
| outcome-only (`bin`) | 10 | 0 | 3 | 20 | 11 | .392 |
| timing-aware (`v2`) | 13 | **2** | **7** | **35** | 21 | .523 |
| early-gated (`v2g`) | 13 | 0 | 6 | 26 | **25** | .490 |

- **Success does not separate the rewards** (every pairwise McNemar p ≥ 0.34; power ≈ 0.08 for model-vs-model at n = 50; the three models share only 1 solved episode).
- **Behaviour does:** the timing-aware model (`b3C`) reads the anchor in 35/50 (vs SFT p = 0.0004, vs outcome-only `b3A` p = 0.003) and schedules on time in 7 (vs SFT p = 0.03), with the first two strict QT4-2 successes; the early-gated model (`b3D`) reasons about the finish time in 25/50 and has the smallest timing errors (median −17 min vs −37 for `b3A`).
- **Funnel (pooled):** read + reasoned → on time 22% (16/74); read only 2% (1/46); no read 2% (2/130). After a correct read, errors are arithmetic slips and device-API mistakes (11 on-time-but-failed episodes in `b3C` and `b3D`).
- **Mechanism (Babel pool the models trained on; `results/analysis/stage3_mechanism.txt`):** `bin` and `v2` give a loophole pass ≈ +1 advantage (+0.98, +0.93); `v2g` makes it negative (−0.21). `v2` pays most for reading the anchor (+0.33 vs +0.14), and `v2` and `v2g` both pay for reading *and* reasoning about it (+0.30 vs +0.07 for `bin`). For schedules within 5 min of gold, `v2g` gives +1.52, `v2` +0.55 and `bin` −0.14; `v2g` also rewards scheduled-but-not-early failures (+1.38 vs −0.43 for `bin`), so it teaches "don't be early" more than "succeed", and only 14/24 groups carry signal. The early-gated model's (`b3D`) rise in `get_room_states` calls is not explained by its reward (all three rewards favour the 8 pool rollouts that call it, `v2g` least) and may be seed noise. The Kaggle pool gives the same signs (`stage3_mechanism_kaggle.txt`).
- **Partial credit (`eq1`, scored offline on the same pool, never trained):** its advantages correlate with `v2`'s at r = 0.94 (0.936, computed from columns `adv_eq1` and `adv_v2` of `stage3_mechanism.csv`; the script itself does not print it) and also pay a loophole pass +0.97, but give on-time successes less (+1.33 vs +1.93) and schedules within 5 minutes of the target little (+0.18 vs +0.55): partial credit is the timing-aware reward without its timing incentive (`stage3_mechanism.txt`, column `eq1`).
- Stage 2 model (iteration 1) on Babel: QT4-1 12/50 (strict 9, R̄ .567), QT4-3 0/50 (R̄ .033).
