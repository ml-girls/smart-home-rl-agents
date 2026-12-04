# data

Inputs read by the simulator, the evaluators and the training pipeline. Paths in this folder are hard-coded in scripts and cluster jobs, so do not rename anything.

- `benchmark/`: the upstream SimuHome benchmark episodes (50 feasible episodes per query type and split are used for final numbers; never used for training or selection).
- `train_q2/`: the 24 QT4-2 training episodes used in Stage 3 (no query or home-config overlap with the benchmark; `results/leak_audit_train_q2.txt`).
- `b3A.jsonl`, `b3C.jsonl`, `b3D.jsonl`: the Stage 3 GRPO training records for the outcome-only, timing-aware and early-gated models, built by `scripts/build_rl_recipe.py` from the shared rollout pool (`scripts/babel/stage3.sbatch`).
- `docs/clusters/`: Matter cluster documentation; `vector_db/`: its FAISS index, used by the agent's `get_cluster_doc` tool.

Not committed (they lived on the training machine): the SFT episodes and teacher traces, the QT4-1 RL training episodes (`data/train2`) and the dev set (`data/dev`). The SFT records themselves are committed as `results/datasets/sft_v2.jsonl`.
