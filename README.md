# smart-home-rl-agents

Small (≤4B) on-device LLMs score near 0% at scheduling future smart-home actions; we test whether RL with simulator feedback fixes what SFT can't.

10-417/617 Intermediate Deep Learning project (Fall 2026) — Shikha Bhat, Preetika Verma.

## Setup

We build on [SimuHome](https://github.com/holi-lab/SimuHome) (ICLR 2026). Its license (CC BY-NC-ND 4.0) does not allow redistributing modified copies, so it is **not** vendored here — clone it next to this repo:

```
Project/
├── SimuHome-main/          # upstream SimuHome (git clone https://github.com/holi-lab/SimuHome.git SimuHome-main)
└── smart-home-rl-agents/   # this repo
```

```bash
brew install uv ollama
cd SimuHome-main && uv sync          # installs Python 3.13 + deps
cp ../smart-home-rl-agents/.env.example .env   # fill in keys locally; never commit .env
```

Local small models (Ollama, 16k context, 1024-token output cap per step):

```bash
ollama pull qwen3:4b-instruct && ollama pull llama3.2:3b
ollama create qwen3-4b-16k    -f ../smart-home-rl-agents/configs/ollama/Modelfile.qwen3-4b-16k
ollama create llama3.2-3b-16k -f ../smart-home-rl-agents/configs/ollama/Modelfile.llama3.2-3b-16k
```

All commands below run from `SimuHome-main/`.

## Pipeline

| Step | Command | Notes |
|---|---|---|
| Generate QT4-1 training episodes (seeds 1001–1300) | `uv run simuhome episode --spec ../smart-home-rl-agents/configs/gen_spec.train_qt4-1_feasible.yaml` (and `_infeasible`) | Generator LLM: gpt-oss-120b via Fireworks (paper used gpt-5-mini). Output: `data/train/<run_id>/episodes/` |
| Zero-shot ReAct baseline | `uv run simuhome eval-start --spec ../smart-home-rl-agents/configs/eval_spec.smoke_ollama.yaml` | Same protocol as the paper: ReAct, temperature 0, ≤20 steps, simulator scoring for feasible, 3-vote LLM judge for infeasible |
| Teacher trajectories for SFT | `uv run simuhome eval-start --spec ../smart-home-rl-agents/configs/eval_spec.teacher_pilot.yaml` | Strong model on training episodes; keep only successes (paper: 204 GPT-5.1 successes) |
| Build SFT data | `uv run python ../smart-home-rl-agents/scripts/build_sft_data.py --runs experiments/teacher_* --episodes data/train/*/episodes --out ../sft/train.jsonl` | One example per assistant turn, exact inference-time prompt; train with completion-only loss |
| Aggregate results | `uv run simuhome aggregate-all --dir experiments/<run_id>` | |

## Deviations from the SimuHome paper

- Benchmark snapshot in upstream repo was regenerated after the paper (their README notes Table 1 won't match exactly).
- Small models run 4-bit quantized via Ollama on an M4 MacBook; 16k context; 1024 max new tokens per step (upstream sets no cap; without it small models can loop for thousands of tokens).
- Episode generator and LLM judge use gpt-oss-120b (Fireworks) instead of gpt-5-mini. Feasible QT2–QT4 scores are simulator-checked and unaffected.
