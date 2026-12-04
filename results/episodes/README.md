# results/episodes

Per-episode output of every evaluation and rollout run in this project, copied from the simulator's `experiments/` folder. Each episode file contains the request, every step the agent took (its thought, the tool it called, the tool's reply), the workflows it scheduled, and the official evaluation result. Every analysis in `scripts/analysis/` reads from here.

Folder names follow `<tag>_<query type>_s<shard>`: a 50-episode benchmark run is split into 5 shards of 10 episodes. Each shard folder holds a subfolder named after the served model with one `<query type>_feasible_seed_<n>.json` per episode; most also keep the run's spec and manifest (the Stage 3 `pb3*` folders have the episode files only). Folders ending in `_rr1` or `_rr2` are rerun rounds: episodes that hit an infrastructure error (simulator or server failure, not a model error) were run again there.

| Folder prefix | Run |
|---|---|
| `pbase_*`, `psft4t_*` | Zero-shot Qwen3-4B and the SFT model on the benchmark |
| `ps2A1_*` | Stage 2 model (outcome-only GRPO, iteration 1) on the QT4-2 benchmark |
| `pb3A_*`, `pb3C_*`, `pb3D_*` | Stage 3 outcome-only, timing-aware and early-gated models on the QT4-2 benchmark |
| `pscr_*_dev_*`, `s2A1dev*` | Stage 1 recipes and Stage 2 iterations on the dev set |
| `b3poolq2_j1` to `j8` | The Stage 3 training pool on Babel: 8 SFT rollouts (one per folder) on each of the 24 QT4-2 training episodes. All three Stage 3 models were trained on this pool |
| `s3poolq2_j1` to `j8` | The same kind of pool sampled on Kaggle (used only for a cross-check of the Stage 3 reward analysis) |

Some runs contain a few more files than episodes because episodes that hit infrastructure errors were rerun; the analyses keep the non-error result.
