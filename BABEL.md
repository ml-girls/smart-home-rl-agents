# Babel rerun (W&B)

Extract in your home directory (creates ~/SimuHome). If the directory exists, reconcile files before overwriting.

```bash
cd ~/SimuHome
bash scripts/setup_babel.sh
MAX_STEPS=5 SAVE_MERGED=0 WANDB_MODE=offline sbatch scripts/sft_babel.sbatch
# Only after smoke test succeeds:
OUT=$PWD/ckpt/sft4b_paper WANDB_MODE=offline sbatch scripts/sft_babel.sbatch
```

For online tracking, authenticate with `.train-venv/bin/wandb login` and use `WANDB_MODE=online` if compute nodes have network access. Offline runs are under `runs/wandb/wandb`; sync individual run directories using `.train-venv/bin/wandb sync <offline-run-directory>`.

SFT uses the archived teacher traces. Check quota before full SFT; set RUN_ROOT and OUT to allocated storage as needed. HF cache defaults to RUN_ROOT/hf.

The original GRPO trainer now optionally logs optimization metrics to W&B. Archived rollout datasets are not fresh on-policy data for a newly trained SFT model. For controlled A/B/C reruns, first recover or regenerate data/train2 and data/dev with original split definitions, set up vLLM and the embedding service, configure .env, and adapt legacy orchestration to Slurm. Historical metrics are not new runs. GPU execution and environment installation have not been tested.
