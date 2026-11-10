# Baseline summary (QT4 feasible, 50 episodes per split)

Generated 2026-11-07. Success = evaluator score == 1. score == -1 (max steps without finish / crash) counts as failure. Mean partial R = mean of `reward()` from smart-home-rl-agents/rl/reward.py (R = succ + 0.5 * partial; draft weights). Llama final = old baseline_ollama_* results with doc-fix seeds overridden by baseline_v2_llama_docfix_*. Updated 2026-11-08 with Qwen3-4B v2 qt4-2 and qt4-3 (both models, v2 harness).

| Model | Split | n | Success | Acc | # score=-1 | Mean partial R |
|---|---|---|---|---|---|---|
| Llama-3.2-3B (old) | qt4-1 | 50 | 0/50 | 0% | 11 | 0.089 |
| Llama-3.2-3B (final: old + docfix seeds [24, 32, 37, 39]) | qt4-1 | 50 | 0/50 | 0% | 12 | 0.087 |
| Qwen3-4B (old) | qt4-1 | 50 | 0/50 | 0% | 0 | 0.098 |
| Qwen3-4B (v2) | qt4-1 | 50 | 0/50 | 0% | 0 | 0.074 |
| Llama-3.2-3B (old) | qt4-2 | 50 | 1/50 | 2% | 4 | 0.108 |
| Llama-3.2-3B (final: old + docfix seeds [7, 8, 24, 30, 38, 43, 47, 51, 55]) | qt4-2 | 50 | 1/50 | 2% | 7 | 0.096 |
| Qwen3-4B (old) | qt4-2 | 50 | 1/50 | 2% | 0 | 0.163 |
| Qwen3-4B (v2) | qt4-2 | 50 | 0/50 | 0% | 0 | 0.106 |
| Llama-3.2-3B (v2) | qt4-3 | 50 | 0/50 | 0% | 13 | 0.094 |
| Qwen3-4B (v2) | qt4-3 | 50 | 0/50 | 0% | 0 | 0.166 |

## SFT v2 (Qwen3-4B + LoRA, teacher-distilled on qt4-1 train) — 2026-11-09

Same harness/specs as the Qwen3-4B v2 baseline; only the model differs. Served via Ollama as Q4_K_M GGUF
(double quantization: LoRA trained on MLX 4-bit base, fused dequantized, re-quantized). The adapter emits an
empty `<think></think>` block before its JSON, so the GGUF chat template prefills it (sft/v2/chat_template_sft.jinja).

"Strict" success = evaluator success AND every schedule_workflow start time within ~1 min of the gold goal time.
The SimuHome evaluator only checks device state in a ±30 s window around the gold time, so persistent
"power on" goals also pass when the action fires early (5 of the 10 qt4-2 SFT successes acted 20–90 min early).

| Model | Split | Success | Strict success | # score=-1 | Mean partial R | Invalid turns | Gave up ("cannot") |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (v2 base) | qt4-1 | 0/50 | 0/50 | 0 | 0.074 | 42/218 | 12 |
| Qwen3-4B SFT | qt4-1 | 3/50 | 3/50 | 0 | 0.300 | 2/388 | 1 |
| Qwen3-4B (v2 base) | qt4-2 | 0/50 | 0/50 | 0 | 0.106 | 28/231 | 37 |
| Qwen3-4B SFT | qt4-2 | 10/50 | 5/50 | 4 | 0.409 | 0/389 | 1 |
| Qwen3-4B (v2 base) | qt4-3 | 0/50 | 0/50 | 0 | 0.166 | 21/236 | 28 |
| Qwen3-4B SFT | qt4-3 | 0/50 | 0/50 | 10 | 0.193 | 0/416 | 11 |

SFT score=-1 episodes are all "explicit finish action is required" (20 steps without finish).

## Toy GRPO (single-turn absolute-time prediction, Qwen3-4B MLX LoRA r8, G=6, 2 prompts/step, lr 2e-5, 60 steps)

Held-out (50 eps): mean reward 0.265 -> 0.119, exact 2% -> 0%. Train reward by 10-step window:
0.253, 0.199, 0.206, 0.325, 0.169, 0.126; groups with non-zero variance fell from 20/20 to 5/20
(policy collapsed to tied, mostly zero-reward outputs). No KL penalty; lr/LoRA scale likely too high.

### Toy GRPO run 2 (2026-11-09, lr 2e-6, beta 0.04 k3 KL, 60 steps, G=6, 2 prompts/step)
- Held-out (50) mean R: .265 -> .285 (step 20) -> .325 (step 40, best adapter) -> .314 (final). Exact: 2% -> 6%.
- Groups with reward variance: 18/20 first 10 steps -> 14/20 last 10 (run 1: 20/20 -> 5/20). Train reward .232 -> .309.
- Out: sft/v2/grpo_toy2_qwen3-4b/{metrics.jsonl,adapters.safetensors,adapters_best.safetensors}

### Toy GRPO runs 3-4 (2026-11-10 overnight, sft/overnight3.sh; same seed/prompts/held-out as run 2)
| Run | lr | beta | Steps | Held-out R (evals) | Exact | Variance groups first10 -> last10 |
|---|---|---|---|---|---|---|
| 3 | 5e-6 | 0.04 | 100 | .265 -> .232 (25) -> .284 (50) -> .292 (75) -> .269 | 2% -> 4% | 16/20 -> 15/20 |
| 4 | 2e-6 | 0 | 60 | .265 -> .291 (20) -> .298 (40) -> .304 | 2% -> 2% | 18/20 -> 15/20 |
Takeaway: lr is what fixed run 1's collapse (run 4 stable without KL). KL at 2e-6 adds little (.314 vs .304, within noise on 50 tasks). 5e-6 noisy, no net gain.
