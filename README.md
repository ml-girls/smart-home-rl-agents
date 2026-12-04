# Teaching a small smart-home agent *when* to act: GRPO + LoRA on SimuHome

10-617 Intermediate Deep Learning course project (Carnegie Mellon University, Fall 2026) by Shikha Bhat and Preetika Verma.

## The problem

A voice assistant that runs on a home hub instead of in the cloud keeps household data private, but it has to fit in a few billion parameters. Models that small handle immediate commands well and fail at **scheduling**: "twenty minutes after the dishwasher finishes, turn on the dining-room light" requires reading when the dishwasher will finish, adding twenty minutes, and registering a workflow for that moment. On the [SimuHome](https://openreview.net/forum?id=LCS1WsGvha) (ICLR 2026) benchmark, 4B-parameter models solve almost none of these episodes. We asked whether reinforcement learning with the simulator as the reward source can teach a small model to schedule, and which reward it should use.

We use three SimuHome scheduling types, 50 test episodes each:

- **QT4-1, time-based** ("in 20 minutes"): the type we train on.
- **QT4-2, event-based** ("20 minutes after the dishwasher finishes"): the agent must read the appliance's remaining run time.
- **QT4-3, coordinated**: several devices whose times depend on each other.

## What we did

1. **Baseline.** Ran Qwen3-4B zero-shot inside SimuHome's unmodified ReAct agent. It solves 0, 2 and 0 of 50 episodes, mostly because it cannot produce valid tool calls.
2. **Supervised fine-tuning (SFT).** Had a large teacher model (gpt-oss-120b) run the same agent on generated QT4-1 episodes, kept only the 122 runs the simulator scored as successes, and trained a LoRA adapter on them.
3. **Found a loophole in the official evaluator.** SimuHome checks each device only in a ±30 s window around the target time, so an action that sets a lasting state (a light left on) passes even if it fires an hour early. We added **strict success**: a success in which every action starts within 60 s of its target. Every result in this project is reported both ways.
4. **Stage 1: GRPO recipe screen.** Twelve one-factor variations of GRPO (reward, normalisation, KL weight, clipping, group selection, exploration, update size, RL without SFT) applied as one update to the SFT model and compared on a validation set.
5. **Stage 2: on-policy GRPO** with an outcome-only reward (1 for success, 0 otherwise) for three iterations, using the update size from Stage 1 that actually moved the model.
6. **Stage 3: controlled reward comparison on QT4-2.** One shared pool of SFT rollouts, scored three ways, one model trained per reward from the same starting point and random seed, so only the reward differs:
   - **outcome-only** (the control);
   - **timing-aware**: on-time successes score above early ("loophole") successes, which score above failures;
   - **early-gated**: anything scheduled more than 60 s early scores 0.

   We also scored the pool with our midway **partial-credit** reward without training on it, to see what it would have reinforced.
7. **Analysis.** Timing audit of every scheduled action, failure breakdown, paired significance tests, detection of whether the agent read the triggering appliance, and the GRPO advantage each reward gives each behaviour.

## Results

Benchmark test set, 50 episodes per type, shown as official successes / strict successes:

| Model | QT4-1 | QT4-2 | QT4-3 |
|---|---|---|---|
| Qwen3-4B zero-shot | 0 / 0 | 2 / 0 | 0 / 0 |
| SFT (122 teacher demonstrations) | 12 / 10 | 9 / 0 | 0 / 0 |
| Stage 2: on-policy GRPO, outcome-only | 12 / 9 | 14 / 0 | 0 / 0 |
| Stage 3: outcome-only | not run | 10 / 0 | not run |
| Stage 3: timing-aware | not run | 13 / **2** | not run |
| Stage 3: early-gated | not run | 13 / 0 | not run |

What we learned:

- **SFT works on the trained type, and its apparent transfer is the loophole.** SFT lifts QT4-1 from 0 to 12 (p < 0.001). Its 9 QT4-2 successes all fired between 1.5 and 89 minutes early: the model learned "N minutes from now" and applies it even when the request says "after the dishwasher finishes".
- **Outcome-only RL learns the shortcut.** It raises QT4-2 from 9 to 14, and all 14 successes are early. Without the strict metric this would look like transfer.
- **The reward changes when the agent acts, not how often it succeeds.** The three Stage 3 models do not differ significantly in success (p ≥ 0.34). Their behaviour does differ: the timing-aware model reads the triggering appliance in 35 of 50 episodes, against 20 for outcome-only, and produces the first two strictly on-time QT4-2 successes. The early-gated model cuts the median timing error from 37 to 17 minutes early.
- **Partial credit would not have helped on QT4-2.** With no timing term on event-based episodes, it pays a loophole success as much as outcome-only does.
- **Even on-time schedules often fail on device commands.** On QT4-1 the largest failure class for SFT (18 of 38 failures) schedules at the right time but uses a wrong command or value, and 11 of the 13 on-time QT4-2 episodes of the timing-aware and early-gated models still fail because they write a read-only or nonexistent attribute. The scheduler accepts these plans without complaint. On QT4-2 the most common failures are still early schedules and unfinished episodes.

The full numbers and statistical tests are in [results/](results/); the method, the result tables and the report-to-script mapping are in [docs/](docs/).

Code and result files use development labels (arm A, `b3C`, `v2g`, ...). [docs/method.md](docs/method.md#names-used-in-this-repository) maps them to the names used here.

## Repository layout

| Folder | Contents |
|---|---|
| [`scripts/`](scripts/) | **Our code**: SFT and GRPO training, the rewards, our metrics, the analyses behind the report, and job launchers |
| [`src/`](src/) | **SimuHome (upstream)**: the simulator, the ReAct agent and the official evaluator, with optional settings and one robustness fix added |
| [`prompts/`](prompts/) | **SimuHome (upstream)**: the agent and episode-generation prompts, unchanged |
| [`data/`](data/) | Benchmark episodes, Stage 3 training episodes and records, device documentation |
| [`results/`](results/) | Metrics and per-episode results of every run, training logs, and analysis outputs |
| [`docs/`](docs/) | Method, full result tables, and how to reproduce each table and figure of the report |
| [`reports/`](reports/) | Submitted course reports |

## Quickstart

```bash
uv sync --locked                                          # Python 3.13 environment (.venv) for the simulator and analyses
uv run python scripts/analysis/stage3_bench.py            # re-derive the Stage 3 results from the committed per-episode files
PY=".venv/bin/python" scripts/analysis/analyze_all.sh --no-sync   # timing audit, failure breakdown, paired tests and figures
```

Run commands from the repository root. The analyses need only committed files. The figures are drawn with `python3` and need matplotlib, which is not part of the locked environment (`pip install matplotlib`). Training and evaluation need a GPU, vLLM, and the LoRA adapters from the GitHub release `outputs-2026-11-18`; see [docs/method.md](docs/method.md).
