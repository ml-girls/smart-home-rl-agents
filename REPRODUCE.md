# Reproduce our results (one page)

Everything below runs locally for free. Paid API calls were only needed to generate practice episodes and teacher trajectories, and those outputs are in the shared bundle, so you do not need to regenerate them. Commands assume an Apple Silicon Mac (MLX is Mac-only). On a Linux/CUDA box, the Ollama evaluation steps work unchanged; SFT and toy GRPO would need a port to PEFT/TRL.

## 1. Set up (≈20 min)

```bash
mkdir Project && cd Project
git clone https://github.com/ml-girls/smart-home-rl-agents.git
git clone https://github.com/holi-lab/SimuHome.git SimuHome-main
smart-home-rl-agents/scripts/apply_patches.sh SimuHome-main          # 4 patches, order matters
brew install uv ollama && (cd SimuHome-main && uv sync)
ollama pull qwen3:4b-instruct && ollama pull llama3.2:3b && ollama pull nomic-embed-text
C=smart-home-rl-agents/configs/ollama
ollama create qwen3-4b-16k    -f $C/Modelfile.qwen3-4b-16k
ollama create llama3.2-3b-16k -f $C/Modelfile.llama3.2-3b-16k
python3 -m venv sft/.venv && sft/.venv/bin/pip install mlx-lm
tar xzf shared_artifacts_2026-11-10.tar.gz      # from Shikha (Drive), unpack inside Project/
export SIMUHOME_EMBED=ollama                      # needed for EVERY SimuHome run
```

The bundle adds, in place: validated QT4-1 practice episodes (`SimuHome-main/data/train/train_qt4-1_feasible_v2_clean/`), SFT train/valid data (`sft/v2/data/`), the final SFT adapter (`sft/v2/adapters_qwen3-4b/`), the best toy-GRPO adapter (`sft/v2/grpo_toy2_qwen3-4b/`), and our eval run folders (`SimuHome-main/experiments/{baseline_v2_*,baseline_ollama_*,sft_v2_qwen_*}`) so you can recompute rewards without rerunning anything.

Check it works: `cd SimuHome-main && uv run simuhome eval-start --spec ../smart-home-rl-agents/configs/eval_spec.smoke_ollama.yaml` (3 episodes, a few minutes).

## 2. What to run (from `SimuHome-main/`, `C=../smart-home-rl-agents`)

| Goal | Command | Time on M4 16 GB |
|---|---|---|
| Recompute our rewards (no models) | `uv run python $C/rl/reward.py experiments/<run_id> --episodes data/benchmark` | seconds |
| Zero-shot baseline, one split | `uv run simuhome eval-start --spec $C/configs/eval_spec.baseline_v2_qwen_qt4-1_feasible.yaml` (also `_qt4-2_`, `baseline_v2_qt4-3_` for both models) | 1.5–2.5 h per split |
| Retrain SFT (optional; adapter is in the bundle) | `../sft/.venv/bin/python -m mlx_lm lora --model mlx-community/Qwen3-4B-Instruct-2507-4bit --train --data ../sft/v2/data --adapter-path ../sft/v2/adapters_qwen3-4b --mask-prompt --batch-size 1 --num-layers 16 --iters 200 --learning-rate 1e-5 --max-seq-length 7168 --grad-checkpoint` | ≈4.5 h |
| Serve the SFT model in Ollama | `$C/scripts/export_sft_gguf.sh ../sft/v2/adapters_qwen3-4b ../sft/v2 <llama.cpp checkout>`, copy `$C/configs/ollama/Modelfile.qwen3-4b-sft-16k` into `../sft/v2/`, then `ollama create qwen3-4b-sft-16k -f ../sft/v2/Modelfile.qwen3-4b-sft-16k` | under 1 h, needs ~18 GB free disk |
| Evaluate SFT | `uv run simuhome eval-start --spec $C/configs/eval_spec.sft_v2_qwen_qt4-1_feasible.yaml` (and `-2`, `-3`) | 1.5–3 h per split |
| Toy GRPO, best settings | `../sft/.venv/bin/python $C/rl/toy_grpo.py --episodes data/train/train_qt4-1_feasible_v2_clean/episodes --out ../sft/v2/grpo_mine --lr 2e-6 --beta 0.04 --eval-every 20` | ≈2.5 h (60 steps) |
| Toy GRPO lr/KL sweep | `$C/scripts/grpo_sweep.sh` (edit the two `run` lines for new settings) | ≈4 h |

Results land in `experiments/<run id>/`; summarize with `uv run simuhome aggregate-all --dir experiments/<run id>`. Each toy GRPO run writes `metrics.jsonl` (one line per step plus held-out evals) and `adapters.safetensors` / `adapters_best.safetensors`.

## 3. Numbers you should get

Successes (out of 50) / mean partial reward: Qwen3-4B base 0 / .074 (QT4-1), 0 / .106 (QT4-2), 0 / .166 (QT4-3); SFT 3 / .300, 10 / .409, 0 / .193. Toy GRPO held-out R .265 → ~.31 at lr 2e-6. Greedy decoding through Ollama is not bit-exact across machines, so expect ±1–2 successes and ±.02 reward. Full tables: `results/baseline_summary.md`.

## 4. Gotchas that cost us time

- **One GPU job at a time.** Never run MLX training while Ollama has a model loaded (`ollama ps`, then `ollama stop <name>`); our Mac kernel-panicked once.
- **Always use the `-16k` model names.** Ollama's default 4k context silently truncates the ReAct prompt.
- **Set `SIMUHOME_EMBED=ollama`.** Without it the doc tool returns 401 and episodes that use it fail.
- **Never set `SIMUHOME_TEACHER_HINT` or `SIMUHOME_ERROR_DETAIL` for evaluation.** They are for teacher data only.
- **Check `df -h` before the SFT export.** It writes ~18 GB of intermediates; we filled the disk once.
- **Score -1 counts as a failure** (no `finish` within 20 steps); accuracy is always out of all 50 episodes.
- **Look at strict success, not only success.** The evaluator passes "turn on" goals that fire early.

## 5. Open directions (ideas for your runs)

Multi-turn GRPO on full ReAct episodes starting from the SFT adapter at lr 2e-6; outcome-only vs. partial-credit reward at equal compute; scoring strict timing in the reward so it cannot be hacked by acting early; more toy GRPO seeds to put error bars on the .30–.31 result.
