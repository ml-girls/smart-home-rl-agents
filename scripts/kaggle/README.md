# scripts/kaggle

Kaggle notebooks for runs done on Kaggle's free T4 GPUs (fp16, since T4s do not support bf16).

| Notebook | What it ran |
|---|---|
| `armAC_bench.ipynb` | The QT4-2 benchmark of the Stage 2 model (iteration 1 adapter, downloaded from the GitHub release); results in `results/metrics_ps2A1.json` and `results/episodes/ps2A1_*`. The notebook also contains an earlier outcome-only vs timing-aware comparison on QT4-1, switched off (`SKIP_AC=1`) and never run |
| `stage3_arm.ipynb` | The first, Kaggle version of the Stage 3 design: one shared QT4-2 rollout pool scored by the three rewards, one GRPO update each, QT4-2 benchmark. It trains on only 120 of the 192 pool rollouts, so the reported Stage 3 models are the Babel runs (`scripts/babel/stage3.sbatch`); only its rollout pool, `results/episodes/s3poolq2_*`, is used, as a cross-check of the reward analysis |

Each notebook clones this repository (a read-only GitHub token goes in Kaggle Secrets), installs the simulator and vLLM, downloads the SFT adapter from the GitHub release `outputs-2026-11-18`, and runs the same scripts as the cluster jobs. Instructions are in each notebook's first cell.
