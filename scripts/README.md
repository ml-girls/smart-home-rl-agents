# scripts

Everything we wrote on top of the upstream SimuHome code. Run every command from the repository root; Python modules import each other as `scripts.<module>`.

The files directly in this folder are the core pipeline. They stay at these paths because the cluster jobs in `babel/` and the Kaggle notebooks in `kaggle/` call them by path.

| File | Role |
|---|---|
| `build_sft.py` | Turns successful teacher traces into SFT records |
| `train_seq.py` | Multi-turn LoRA training (SFT, and advantage-weighted RL updates) |
| `serve_lora.sh` | Serves a base model plus one LoRA adapter with vLLM |
| `build_rl_recipe.py` | Scores a rollout pool with a reward (`REWARD=bin` outcome-only, `eq1` partial credit, `v2` timing-aware, `v2g` early-gated) and writes GRPO training records |
| `grpo_train2.py` | GRPO update: PPO clipping, KL to the SFT reference, token-level loss |
| `reward_v2.py` | Timing-aware reward (`v2`) and its components (used by the builder and the analyses) |
| `metrics.py` | Success, strict success and mean partial-credit reward per split; writes `results/metrics_<tag>.json` |
| `timing_audit.py` | Signed timing error per goal; shared by the builder and most analyses |
| `infra_failed.py` | Lists episodes that hit infrastructure errors so `specs/run_eval_splits.sh` can rerun them |

| Subfolder | Contents |
|---|---|
| [`analysis/`](analysis/) | Offline analyses behind the report's tables and figures |
| [`chains/`](chains/) | Stage 1 and Stage 2 job chains from the original single-GPU machine |
| [`specs/`](specs/) | Evaluation and episode-generation launchers and spec templates |
| [`babel/`](babel/) | Slurm jobs for the Babel cluster (Stage 3 and the Stage 2 benchmark); see its README |
| `kaggle/` | Kaggle notebooks for the Stage 2 QT4-2 benchmark (`armAC_bench.ipynb`) and one Stage 3 model (`stage3_arm.ipynb`) |
