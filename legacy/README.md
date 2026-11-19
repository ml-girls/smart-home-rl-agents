# Legacy material (not used for the final results)

Kept for the record; nothing here feeds the numbers in the main README or the final report.

- `README_OLD.md`: the earlier README (expert-trace SFT, Qwen3-1.7B exploratory runs, light-SFT study). The expert-trace SFT was dropped because its device rules were partly derived from benchmark failures.
- `scripts/`: chains and tools of those earlier phases (1.7B runs, `lite_*`, `rl4b_*`, `final*_chain.sh`, oracle/expert trace builders, first GRPO trainer `grpo_train.py`).
- `specs/`: evaluation specs and launchers used only by those phases.
- `results/`: metrics of those phases (`metrics_lite*`, `metrics_rl4b*`, `metrics_sft4b`, `metrics_base_q4b`).

The scripts were written to run from the repository root (`scripts/...`, `specs/...`); run them from a checkout of the `preetika` branch if you need to reproduce them.

The original midway pipeline of this repository (Ollama baselines, MLX SFT, toy GRPO) is on the `midway-legacy` branch.
