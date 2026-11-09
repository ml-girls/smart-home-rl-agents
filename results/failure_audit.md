# Baseline failure audit (read-only)

Date: 2026-11-08. Scope: zero-shot ReAct baselines on the SimuHome feasible qt4 splits, 8 runs × 50 episodes.
No project files edited and no models run. The audit scripts were scratch code (not committed):
- `load.py`: run loader. It uses `partial_trace` when the top-level steps are empty.
- `stats.py`: mechanical stats plus a validator for scheduled steps. The validator checks each step against the simulator's command signatures, which were extracted with AST into `sigs.json`.
- `fails.py`: classifies parse failures.
- `checks.py`: checks for truncation, give-ups and context size.
- `timing.py`: compares scheduled start times with gold times and with clock drift.
- `classify.py`: assigns one primary category to each failed episode. Its output is in `classify_out.txt`.

Categories: **A** = real model error. **B** = bug in our setup or harness. **C** = flaw in the benchmark design. **D** = unclear.

## 1. Per-run counts (primary category per failed episode)

| Run (dir) | Succ | A | B | C | D | Main A sub-types |
|---|---|---|---|---|---|---|
| qwen qt4-1 v2 (`baseline_v2_qwen_qt4-1_feasible`) | 0 | 50 | 0 | 0 | 0 | 21 format, 16 no control action, 12 collapsed multi-time goals into one workflow |
| qwen qt4-2 v2 (`baseline_v2_qwen_qt4-2_feasible`) | 0 | 50 | 0 | 0 | 0 | 39 gave up / no control action, 7 format |
| qwen qt4-2 old (`baseline_ollama_qt4-2_feasible`) | 1 (s59) | 49 | 0* | 0 | 0 | 35 no control action, 6 format, 6 wrong value/time |
| qwen qt4-1 old (`baseline_ollama_qt4-1_feasible`) | 0 | 50 | 0* | 0** | 0 | 20 collapsed, 18 format, 10 no control |
| qwen qt4-3 v2 (`baseline_v2_qt4-3_feasible/qwen3-4b-16k`) | 0 | 50 | 0 | 0 | 0 | 17 no control, 14 format, 12 wrong, 7 calls rejected |
| llama qt4-3 v2 (`baseline_v2_qt4-3_feasible/llama3.2-3b-16k`) | 0 | 47 | 2 | 1 | 0 | 16 calls rejected (hallucinated cmd/cluster), 11 max-steps, 9 format |
| llama qt4-1 final (old run + docfix seeds 24,32,37,39) | 0 | 39 | 0 | 1 | 10 | 13 format, 10 max-steps (no trace), 7 wrong, 6 collapsed |
| llama qt4-2 final (old run + 9 docfix seeds) | 1 | 45 | 0 | 0 | 4 | 14 calls rejected, 13 wrong, 9 format, 7 max-steps |

\* The old Qwen runs still contain the get_cluster_doc 401 bug (§3.4). It is a setup bug, but it never decided an outcome on its own. Those runs are superseded anyway.
\** In 11 old Qwen qt4-1 episodes, wall-clock drift pushed the start time out of tolerance. All 11 also collapsed several goal times into one workflow, so they are classed A. See §3.6.
D for Llama = the score=-1 "max steps" episodes from the old run, which have no trace saved (raw_responses=0). They are probably A (looping), but this cannot be verified, and context overflow cannot be ruled out.

**Bottom line: the 0/50 results are real.** At most 3 of 400 episodes (B=2, C=1) failed because of setup or benchmark issues rather than the model. One more Llama qt4-1 episode, seed 42, is a possible C case. No episode that would otherwise have succeeded was lost to a harness bug.

## 2. Why Qwen qt4-2 v2 (0/50, goals 0/43) is worse than the old run (1/50, R .163)

The cause is a change in model behaviour that came from the json_object switch. No new bug was found.

| | old (json_schema → alphabetical key order) | v2 (json_object → thought first) |
|---|---|---|
| key order of every turn | `action, action_input, thought` (44/44 eps) | `thought, action, action_input` (50/50) |
| mean steps | 8.34 | 4.06 |
| get_attribute calls (probing appliance state/countdown) | 36 | 2 |
| episodes ending in a give-up "finish" | 15 | 37 (36 of them never queried device state) |
| episodes missing required get_room_devices | 2 | 23 |
| episodes with any control action | 9 | 4 |

- Typical v2 finish, from seed 1 (qwen qt4-2 v2): "I cannot determine when the dishwasher 1 in the kitchen will finish, as there is no information about its current cycle…". The model never calls `get_attribute` on OperationalState/CountdownTime.
- When the model writes its reasoning first, it convinces itself the task is impossible and stops. When the action key is forced first, it picks an exploratory tool, finds the countdown, and gets further. The old seed-59 success fails in v2 on format: 3 malformed `action_input` strings.
- The partial-reward drop (.163 → .106) comes mostly from the required_actions term: v2 gives up before querying the target rooms in 23 episodes.
- **v2 is the protocol-faithful setup.** The paper uses OpenAI strict json_schema, which keeps thought first. The old ordering was an artifact of Ollama's grammar. The v2 number is the correct baseline. Note in the report that the decoding mode measurably changes Qwen's behaviour.
- There were no parse regressions. All of v2's invalid outputs are real malformed nested JSON (§3.3).

## 3. Known setup issues: do they still bite?

### 3.1 Context truncation (16k): yes, in 2 episodes (B)
- llama qt4-3 seed 28: the model called `get_home_state` 19 times. Each observation is about 24k characters (~7k tokens), so the prompt passes 16k tokens by the 2nd call and Ollama truncates it silently. The model then loops; the last turn reads "I will wait for 19 minutes … action get_home_state". Result: max steps, score -1.
- llama qt4-3 seed 18: the cumulative prompt reached about 62k characters by step 14, mostly from 9 `get_cluster_doc` calls.
- No Qwen episode came close: the maximum was about 34k characters, around 11–12k tokens including the system prompt. In the old Llama runs, 14 episodes lack traces and cannot be checked.
- The root issue is partly benchmark design (C): `get_home_state` returns the whole home, which is too big for small-context local models.

### 3.2 num_predict 1024 truncation: not a real problem
Only 6 of about 2,000 raw responses do not end in `}`. All of them are degenerate repetition loops, for example qwen qt4-1 old seed 49: "= 10:45:27 + 21 minutes = 10:45:27 + 21 minutes…". The token cap only cut off output that had already failed. That is a model error.

### 3.3 Parsing and json_object mode: no harness parse bug
- Across all runs, **0** responses had both valid outer JSON and a valid inner `action_input` yet were rejected by the harness. Every invalid turn is malformed nested JSON-in-a-string written by the model.
- Qwen v2: 107 (qt4-1), 49 (qt4-2) and 66 (qt4-3) invalid turns, all "Expecting ',' delimiter" inside `action_input`. The typical error is closing the steps list early, for example from qwen qt4-1 v2 seed 2, step 4: `…"args": {}}], {"tool": "write_attribute", …}]"`.
- Llama: mostly "Extra data", meaning an extra `}`. Example from llama qt4-3 seed 2: `…"command_id": "Pause"}}]}}`.
- Caveat for the report: the paper's output format double-encodes `action_input` as a JSON string, which strongly penalises small models on the long schedule_workflow payloads. This is part of the benchmark design, but the outputs themselves are counted as model errors (A).

### 3.4 get_cluster_doc 401: fixed in every v2/docfix run
- The 401 errors ("You didn't provide an API key") occur only in the superseded old Qwen runs: 18 in qt4-2 old and 2 in qt4-1 old.
- There is 1 "Connection error." in qwen qt4-1 old seed 43.
- The v2, docfix and qt4-3 runs have no doc-tool errors. The remaining get_cluster_doc errors are model argument mistakes, such as a missing `top_k` (which the tool docs mark as required) or passing `cluster_id`.

### 3.5 Silent failures from argument names in scheduled steps: present, but never the only cause
- Validating the steps of successful (200) schedule_workflow calls against the simulator's command signatures turns up wrong argument names in 5 Qwen v2 qt4-1 episodes, 2 Qwen old qt4-1 episodes and 3 Llama qt4-1 episodes.
- The most common is `LevelControl.MoveToLevel` with `{"level": …}`, where the simulator expects other names. Others are `WindowCovering.GoToLiftPercentage` (the simulator wants `lift_percent_100ths`), `FanControl.Step` and `TemperatureControl.SetTemperature`.
- In all 10 episodes except Llama seed 42, the model also made an independent fatal error. Usually it packed 3–4 differently timed goals into one workflow with a single start_time, for example Qwen v2 seeds 19, 20, 36, 45 and 47. Llama seed 33 also set the fan to 70% when 30% was asked. So none of these is purely a benchmark failure (only s42 is a candidate).
- The flaw will matter once models improve. The teacher audit found 166 of 871 teacher steps had wrong argument names. The SFT and RL evaluations should track this.

### 3.6 Wall-clock drift: real in the old Qwen run, rarely in v2
- Goal tolerance is 300 ticks, which is ±30 s. Slow local inference moves the simulator clock forward 40–80 s before the model schedules anything.
- In qwen qt4-1 old, 14 of 25 schedule calls have a start time off from gold by exactly the drift seen in `get_current_time`, by 42–79 s. Examples: seed 5 (+64 s, drift 64 s), seeds 10 and 11 (+44 s and +45 s). The model re-read the clock and added the offset to "now" rather than to the time in the prompt.
- In qwen qt4-1 v2, 11 of 14 start times match gold to the second, because the model used the prompt time. Only seed 24 drifted (+37 s, drift 37 s).
- All drifted episodes also collapsed multi-time goals into one workflow, so drift never decided an outcome. It will matter once models schedule correctly; treat it as a known risk (C) for the SFT and RL evaluations.
- For event-driven qt4-2/qt4-3, drift cancels out if the model uses the observed "now" plus the countdown, since appliances advance on the same clock.

### 3.7 score = -1: almost all real model errors, plus 1 benchmark crash
- llama qt4-3: 13 episodes. 12 hit "explicit finish action is required", meaning 20 steps without `finish`. Of those, 10 are real loops, for example seed 8 repeats execute_command 16 times. The other 2 (seeds 18 and 28) loop because of context truncation; see §3.1. The 13th is seed 64, "Fast Forward Failure" (see below).
- llama qt4-1: 12 episodes. 11 are max-steps; only seed 32 has a trace, and it is a real loop. The 12th is "unknown tool" x3 (seed 4).
- llama qt4-2: 7 max-steps episodes; 3 have traces and are real loops.
- **llama qt4-3 seed 64 (C, mislabelled as infra):** the model scheduled `execute_command` on `LaundryWasherMode` with `attribute_id`/`value` and no `command_id`. schedule_workflow accepted it with a 200. The simulator then crashed with a 500 during the evaluator's `fast_forward_to`, so the harness marked it "infra" with score -1. It should count as a model failure out of 50, which is what we already do.

### 3.8 Gold-rule ambiguity in qt4-1 ("N min after the previous action")
This was not re-measured here. The earlier gold-rule audit found that 3 of 50 benchmark qt4-1 episodes disagree between per-device and sentence-order chaining. No run comes close to being decided by it, since no model gets the unambiguous ones right. It bounds the qt4-1 accuracy ceiling at 47/50 for an agent that uses sentence order.

## 4. Other findings
- **Tool 404s are model errors.** 144 execute_command 404s target devices that exist but use commands that do not, for example `OnOff.Start` and `LaundryWasher.Start` (a cluster the device lacks). 75 more use device IDs that do not exist, and 89 get_device_structure 404s are hallucinated IDs.
- **Minor harness quirk (B, never changes an outcome):** `get_device_structure` has no `REQUIRED_ARGS` entry (src/agents/tools.py:269 `args["device_id"]`). When the model omits `device_id`, it gets back the raw KeyError text `'device_id'` instead of a MISSING_PARAMETERS message. This happened 10 times, mostly in llama qt4-3.
- **No network or timeout errors to Ollama** in any run. There were no Empty Response or Retry Exhausted errors.
- **Missing traces:** the old Qwen and Llama runs lack traces for episodes that crashed. These are Qwen qt4-1 old (18), qt4-2 old (6), Llama qt4-1 (24) and Llama qt4-2 (11). For format crashes this is fine; for max-steps it leaves 14 Llama episodes unverifiable (D).

## 5. Recommendations
1. Report the v2 numbers as the baseline. They follow the paper's protocol and the doc tool works. Report accuracy out of 50, counting -1 as a failure. Add a footnote that the old Qwen runs used alphabetical key order and should not be used.
2. Add a context guard or truncate `get_home_state` observations for Llama. Alternatively, say in the report that 2/50 qt4-3 Llama failures were caused by context overflow.
3. Before SFT and RL evaluations, consider these fixes, since better models will start hitting them:
   - Freeze the simulator clock during LLM calls, or evaluate goals relative to the scheduling time.
   - Validate scheduled steps when they are scheduled, or record silent failures from `get_workflow_status`.
4. The prevalence of "collapsed multi-time goals into one workflow" (12 Qwen v2 episodes, 20 old ones) and of "gave up without probing" makes them good targets for partial-credit reward shaping.
