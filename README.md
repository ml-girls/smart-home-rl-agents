# smart-home-rl-agents

Small (≤4B) on-device LLMs score near 0% at scheduling future smart-home actions; we test whether RL with simulator feedback fixes what SFT can't.

10-417/617 Intermediate Deep Learning project (Fall 2026) — Shikha Bhat, Preetika Verma.

## Overview

We build on [SimuHome](https://github.com/holi-lab/SimuHome) (ICLR 2026), a Matter-protocol smart-home simulator with a ReAct agent harness. We focus on its scheduling query types:

- **QT4-1** (time-based scheduling, e.g. "turn the light on in 10 minutes and dim it 12 minutes after that") — training split.
- **QT4-2** (event-driven) and **QT4-3** (coordinated) — transfer evaluation.

Models under test: Qwen3-4B-Instruct and Llama-3.2-3B (local, 4-bit via Ollama / MLX). Methods: zero-shot ReAct baseline → SFT on teacher trajectories → GRPO with a partial-credit reward (see [rl/README.md](rl/README.md)).

| Path | Contents |
|---|---|
| `patches/` | Our fixes to SimuHome, one patch per concern (see [Bugs found & fixes](#bugs-found--fixes)) |
| `configs/` | SimuHome eval/generation specs and Ollama Modelfiles |
| `scripts/` | Data pipeline (validate, sharded teacher runs, SFT data) and the Mac job queues |
| `rl/` | Partial-credit reward and the toy single-turn GRPO |
| `results/` | Result tables (`baseline_summary.md`), baseline failure audit, per-run toy GRPO metrics (`grpo_toy/`) |

New to the repo? Start with [REPRODUCE.md](REPRODUCE.md), a one-page guide to rerunning our baselines, SFT model and toy GRPO.

## Results so far (midway, Nov 2026)

QT4 feasible benchmark, 50 episodes per split. Cells: successes / strict successes (every scheduled start within ~1 min of gold) / mean partial-credit reward. Full tables in [results/baseline_summary.md](results/baseline_summary.md).

| Model | QT4-1 | QT4-2 (transfer) | QT4-3 (transfer) |
|---|---|---|---|
| Llama-3.2-3B, zero-shot ReAct | 0 / 0 / .087 | 1 / – / .096 | 0 / 0 / .094 |
| Qwen3-4B, zero-shot ReAct | 0 / 0 / .074 | 0 / 0 / .106 | 0 / 0 / .166 |
| Qwen3-4B + SFT (LoRA) | 3 / 3 / .300 | 10 / 5 / .409 | 0 / 0 / .193 |

Strict success matters because SimuHome's evaluator checks device state only in a ±30 s window at the gold time, so a persistent goal ("turn the light on") also passes when it fires early.

Toy single-turn GRPO (Qwen3-4B, predict action start times; 50 held-out tasks, start R = .265, exact 2%):

| Run | lr | KL β | Steps | Held-out R | Exact | Outcome |
|---|---|---|---|---|---|---|
| 1 | 2e-5 | 0 | 60 | .119 | 0% | Collapsed (groups with reward variance 20/20 → 5/20) |
| 2 | 2e-6 | 0.04 | 60 | **.314** | **6%** | Stable, best |
| 3 | 5e-6 | 0.04 | 100 | .269 | 4% | Stable but noisy |
| 4 | 2e-6 | 0 | 60 | .304 | 2% | Stable: the learning rate, not KL, fixed the collapse |

## Setup

SimuHome's license (CC BY-NC-ND 4.0) does not allow redistributing modified copies, so it is **not** vendored here. Clone it next to this repo and apply our patches locally:

```
Project/
├── SimuHome-main/          # upstream SimuHome + our patches
├── smart-home-rl-agents/   # this repo
└── sft/                    # local SFT/GRPO workspace (MLX venv, data, adapters; not in git)
```

```bash
git clone https://github.com/holi-lab/SimuHome.git SimuHome-main
smart-home-rl-agents/scripts/apply_patches.sh SimuHome-main   # add --dry-run to check first

brew install uv ollama
cd SimuHome-main && uv sync                      # Python 3.13 + deps
cp ../smart-home-rl-agents/.env.example .env     # fill in keys locally; never commit .env
```

Patches apply in this order (the script does this): `01-qt41-phrasing`, `02-doc-tool-local-embeddings`, `03-teacher-robustness`, `04-ollama-order-and-crash-logs`. Patches 03 and 04 touch the same files, so the order matters.

Local small models (Ollama, 16k context, 1024-token output cap per step) and the embedding model for the doc tool:

```bash
ollama pull qwen3:4b-instruct && ollama pull llama3.2:3b && ollama pull nomic-embed-text
ollama create qwen3-4b-16k    -f ../smart-home-rl-agents/configs/ollama/Modelfile.qwen3-4b-16k
ollama create llama3.2-3b-16k -f ../smart-home-rl-agents/configs/ollama/Modelfile.llama3.2-3b-16k
```

SFT and toy GRPO use a separate MLX venv: `python3 -m venv ../sft/.venv && ../sft/.venv/bin/pip install mlx-lm`.

### Environment variables

| Variable | Use | When |
|---|---|---|
| `SIMUHOME_EMBED=ollama` | `get_cluster_doc` embeds with local `nomic-embed-text` (index `data/vector_db/matter_index_nomic`, built on first use) | **All runs.** Ollama must be running. |
| `SIMUHOME_TEACHER_HINT=1` | Appends a hint telling the agent to probe a command's argument names before scheduling it | **Teacher data collection only** — never for baselines or evaluation |
| `SIMUHOME_ERROR_DETAIL=1` | Tool errors include the simulator's detail (e.g. `Expected parameters: [...]`) instead of a bare `400 Client Error` | **Teacher only**, paired with the hint |
| `LLM_REQUEST_TIMEOUT`, `LLM_TIMEOUT_RETRIES` | Per-request timeout (default 300 s local / 120 s remote) and timeout retries (default 2) | Optional |
| `FIREWORKS_API_KEY` (in `.env`) | Episode generator and teacher model | Generation / teacher runs |

## Pipeline

All commands run from `SimuHome-main/` (`C=../smart-home-rl-agents`), with `SIMUHOME_EMBED=ollama` exported.

| # | Step | Command | Notes |
|---|---|---|---|
| 1 | Generate QT4-1 practice episodes (seeds 2001–2400) | `uv run simuhome episode --spec $C/configs/gen_spec.train_qt4-1_feasible_v2.yaml` | Generator: gpt-oss-120b via Fireworks (paper: gpt-5-mini); needs patch 01 |
| 2 | Drop episodes whose query disagrees with gold timing | `uv run python $C/scripts/validate_qt41.py 'data/train/train_qt4-1_feasible_v2_seed_2001_2400/episodes/*.json' --copy-to data/train/train_qt4-1_feasible_v2_clean/episodes` | Literal reading of the query must give the gold times (benchmark QT4-1: 47/50 agree) |
| 3 | Teacher trajectories, sharded | `SIMUHOME_TEACHER_HINT=1 SIMUHOME_ERROR_DETAIL=1 $C/scripts/run_sharded.sh $C/configs/eval_spec.teacher_v2.yaml 2001 2349 6` | deepseek-v4p1-flash; 6 parallel simulators; re-run to resume. Seeds 2350–2400 held out for GRPO eval |
| 4 | Build SFT data | `uv run python $C/scripts/build_sft_data.py --runs experiments/teacher_v2_deepseek_qt4-1_feasible_shard* --episodes data/train/train_qt4-1_feasible_v2_clean/episodes --out ../sft/v2/all.jsonl` | Successful trajectories only; one example per assistant turn with the exact inference-time prompt |
| 5 | Prep SFT splits | `../sft/.venv/bin/python $C/scripts/prep_sft.py ../sft/v2/all.jsonl ../sft/v2/data --max-tokens 7168` | ~10% of trajectories held out; old observations shortened to fit the cap (16 GB Mac) |
| 6 | SFT (LoRA) | `../sft/.venv/bin/python -m mlx_lm lora --model mlx-community/Qwen3-4B-Instruct-2507-4bit --train --data ../sft/v2/data --mask-prompt --max-seq-length 7168 --grad-checkpoint ...` | Full flags in `scripts/gpu_queue.sh`. Stop Ollama models first (Metal OOM otherwise) |
| 7 | Export SFT adapter to Ollama | `$C/scripts/export_sft_gguf.sh ../sft/v2/adapters_qwen3-4b ../sft/v2 <llama.cpp checkout>`, then `ollama create qwen3-4b-sft-16k -f <Modelfile next to the .gguf>` | Fuse → GGUF bf16 → Q4_K_M → patched chat template. Needs ~18 GB free disk. Copy `configs/ollama/Modelfile.qwen3-4b-sft-16k` next to the `.gguf` (its `FROM` is relative) |
| 8 | Evaluate SFT | `uv run simuhome eval-start --spec $C/configs/eval_spec.sft_v2_qwen_qt4-{1,2,3}_feasible.yaml` | Same harness as the Qwen v2 baseline; only the model differs |
| 9 | Toy GRPO | `../sft/.venv/bin/python $C/rl/toy_grpo.py --episodes data/train/train_qt4-1_feasible_v2_clean/episodes --out ../sft/v2/grpo_toy2_qwen3-4b --lr 2e-6 --beta 0.04 --eval-every 20` | Single-turn start-time prediction, MLX + LoRA, ~2 min/step on an M4. `scripts/grpo_sweep.sh` runs the lr/KL sweep (runs 3–4) |
| 10 | Reward for any run | `uv run python $C/rl/reward.py experiments/<run_id> --episodes data/benchmark` | Partial credit: success, required actions, valid calls, goal states, schedule timing |

Baselines: `uv run simuhome eval-start --spec $C/configs/eval_spec.baseline_v2_<...>.yaml` (zero-shot ReAct, temperature 0, ≤20 steps, simulator scoring). Aggregate with `uv run simuhome aggregate-all --dir experiments/<run_id>`.

`scripts/teacher_pipeline.sh` runs steps 3–5 end to end; `scripts/gpu_queue.sh` runs the v2 baselines, SFT and toy GRPO one at a time on the Mac GPU (it waits for the flag file `teacher_pipeline.sh` writes). Both assume the `Project/` layout above (override with `PROJECT_DIR`).

### Configs

| Spec | Purpose |
|---|---|
| `eval_spec.baseline_qt4-{1,2,3}_feasible.yaml` | Original zero-shot baselines (results reported in the midway report; run before the fixes below) |
| `eval_spec.baseline_v2_*.yaml` | Baselines on the fixed harness: Qwen full reruns (key-order fix), Llama reruns of only the episodes that called the doc tool, QT4-3 both models |
| `eval_spec.sft_v2_qwen_qt4-{1,2,3}_feasible.yaml` | SFT model (`qwen3-4b-sft-16k` in Ollama) on the same harness as the Qwen v2 baseline |
| `ollama/Modelfile.*-16k`, `ollama/chat_template_qwen3-4b-sft.jinja` | Serving setup: 16k context, 1024-token cap; the SFT template prefills the empty `<think></think>` block the adapter emits |
| `eval_spec.teacher_v2.yaml` | Teacher on the validated v2 practice episodes |
| `eval_spec.smoke_ollama.yaml` | 3-episode smoke test |
| `gen_spec.train_qt4-1_feasible_v2.yaml`, `gen_spec.train_qt4-1_infeasible.yaml` | Practice episode generation |

## Bugs found & fixes

| Problem | Effect | Fix |
|---|---|---|
| `get_cluster_doc` always returned 401: it embeds with OpenAI embeddings, which need an OpenAI key | Every doc lookup failed; teacher episodes that used it succeeded 4/79 vs 31/111 | Patch 02: `SIMUHOME_EMBED=ollama` uses local `nomic-embed-text` with its own FAISS index |
| QT4-1 phrasing ambiguity: "N minutes after the previous action" — gold chains to the same device's previous action, readers chain to the previously mentioned action | Correct reasoning scored as wrong on many generated episodes (teacher success 34% on agreeing episodes vs ~1% on disagreeing ones) | Patch 01 (generator names the device and groups its actions) + `scripts/validate_qt41.py` drops episodes whose literal reading disagrees with gold |
| Ollama's `json_schema` grammar emits keys alphabetically for qwen3-4b (`action`, `action_input`, `thought`) | Qwen acts before it reasons, unlike the schema and one-shot examples | Patch 04: `json_object` mode for Qwen on Ollama only (Llama keeps schema order, so its baselines stay valid); Qwen baselines rerun |
| `schedule_workflow` validates step arguments only when the step fires; Matter docs use different argument names than the simulator | Schedules accepted, then fail silently (240/871 teacher steps) | Patch 03, teacher-only: `SIMUHOME_TEACHER_HINT` (probe the command with `{"_probe": 0}` first) + `SIMUHOME_ERROR_DETAIL` (show the expected parameters). Baselines and evaluation run without it |
| Provider retries could hang forever (no request timeout; SDK retries multiplied the harness's own) | A teacher run stalled for hours on one call | Patch 03: per-request timeouts, `max_retries=0` in the SDK, bounded timeout retries; resume reruns only score -1 episodes |
| Crashed episodes lost their trajectory | Could not debug format failures | Patch 04: error records keep a `partial_trace` (steps, raw responses); stats unchanged |
| Score -1 ("infra") for no `finish` within 20 steps or unknown tool | These are model errors, but would be excluded from accuracy | Counted as failures: accuracy reported out of all 50 episodes; `rl/reward.py` gives R = 0 |

## Deviations from the SimuHome paper

- The benchmark snapshot in the upstream repo was regenerated after the paper (their README notes Table 1 won't match exactly).
- Agents under test run locally, 4-bit quantized via Ollama on an M4 MacBook; 16k context; 1024 max new tokens per step (upstream sets no cap; without it small models can loop for thousands of tokens).
- Episode generator and LLM judge use gpt-oss-120b (Fireworks) instead of gpt-5-mini; teacher is deepseek-v4p1-flash instead of GPT-5.1. Feasible QT2–QT4 scores are simulator-checked and unaffected by the judge.
- Doc-tool embeddings: local `nomic-embed-text` instead of OpenAI embeddings (zero-cost constraint, and the upstream tool returned 401 without a key).
- Practice episodes use our fixed QT4-1 phrasing and are filtered by `validate_qt41.py`; the benchmark itself is unchanged.
- Teacher data is collected with the opt-in argument-probe hint; evaluation never uses it.
- Score -1 episodes count as failures (see above).
- The SFT model is quantized twice (LoRA trained on the MLX 4-bit base, fused and dequantized, re-quantized to Q4_K_M for Ollama) and served with an empty `<think></think>` prefill.
- We report strict success (all scheduled starts within ~1 min of gold) alongside SimuHome's success, because the evaluator's ±30 s state window lets early-firing persistent goals pass.
