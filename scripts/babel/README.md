# Babel (Slurm) runs for the final report

Jobs for the report, each on one GPU per task:

| Job | What it produces | Report use |
|---|---|---|
| `stage3.sbatch` | Stage 3 arms D / A / C on QT4-2 (`results/metrics_pb3{D,A,C}.json`) | Stage 3 rows of Table 1 and the Stage 3 paragraph |
| `eval_armA.sbatch` | Arm A (iteration 1) on QT4-1 and QT4-3 (`results/metrics_armA_babel_{1,3}.json`) | QT4-1 / QT4-3 cells of the GRPO-A row (QT4-2 is already in the repo) |
| `stage3_transfer.sbatch` | Eval only: the existing Stage 3 adapters A / C / D on QT4-1 and QT4-3 (`results/metrics_pb3{A,C,D}_q{1,3}.json`) | Not run yet: would fill the QT4-1 / QT4-3 cells of the Stage 3 rows, which the report currently leaves empty |

Helpers: `setup.sbatch` (runs `setup_babel.sh`) and `setup_vllm.sbatch` build the environments, `merge_sft.sbatch` merges the SFT adapter into the base model for serving, and `check_runs.py` stops a job if a rollout pool or benchmark is incomplete or only has infrastructure failures.

All jobs run from `~/SimuHome` (a clone of this repo, branch `main`) and keep large files in `/data/user_data/$USER/simuhome`.

## 1. Code

```bash
[ -d ~/SimuHome ] || git clone https://github.com/ml-girls/smart-home-rl-agents.git ~/SimuHome
cd ~/SimuHome
# If ~/SimuHome exists but is not a clone on main, the next lines turn it into one: tracked files are overwritten,
# untracked files (.venv, .train-venv, ckpt/, .env) are kept.
[ -d .git ] || git init -q
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/ml-girls/smart-home-rl-agents.git
git fetch origin && git checkout -f -B main origin/main
```

## 2. Environments (skip any you already have)

```bash
sbatch scripts/babel/setup.sbatch          # .venv (simulator, uv sync --locked) + .train-venv (torch, transformers<5, peft, wandb); creates ~/logs, traces/, .env stub
sbatch scripts/babel/setup_vllm.sbatch     # ~/vllm-env (needs a vLLM version with --default-chat-template-kwargs)
```

## 3. Checkpoints (release `outputs-2026-11-18`)

```bash
cd ~/SimuHome
gh release download outputs-2026-11-18 -R ml-girls/smart-home-rl-agents -D ckpt   # sft4b_paper_adapter.tar.gz, armA_iter1_adapter.tar.gz (~245 MB each)
tar xzf ckpt/sft4b_paper_adapter.tar.gz -C ckpt   # -> ckpt/sft4b_paper (LoRA on Qwen/Qwen3-4B)
tar xzf ckpt/armA_iter1_adapter.tar.gz -C ckpt    # -> ckpt/s2A1i1
sbatch scripts/babel/merge_sft.sbatch             # -> /data/user_data/$USER/simuhome/ckpt/sft4b_paper_merged (skip if it already exists)
```

Without `gh`, download the two assets from the release page and copy them to `~/SimuHome/ckpt/`.

## 4. Run (after the merge job has finished)

```bash
cd ~/SimuHome
J=$(sbatch --parsable scripts/babel/stage3.sbatch pool)
sbatch --dependency=afterok:$J --array=0-2 scripts/babel/stage3.sbatch arm
sbatch scripts/babel/eval_armA.sbatch
```

The three Stage 3 arm tasks run in parallel. Every step skips work that is already done, so a preempted job can be resubmitted with the same command. Progress: `squeue -u $USER`; logs in `stage3_*.out` and `eval_armA_*.out`.

Optional W&B training curves: run `.train-venv/bin/wandb login` once and submit with `WANDB_MODE=online sbatch ...` if compute nodes have internet. The default is offline (runs under `~/SimuHome/wandb`, as set by `WANDB_DIR` in `stage3.sbatch`; upload later with `.train-venv/bin/wandb sync <run-dir>`). Never commit an API key.

## 5. Send results back

Note: the `armA_babel_*` episode folders were never committed (only `results/metrics_armA_babel_{1,3}.json` were).

```bash
cd ~/SimuHome
cp -r experiments/pb3*_qt4-2_* experiments/armA_babel_* results/episodes/
git add results/metrics_pb3*.json results/metrics_armA_babel_*.json results/b3*_train_log.jsonl results/rl_recipe_stats.jsonl \
        results/episodes/pb3* results/episodes/armA_babel_*
git commit -m "Stage 3 (D/A/C, QT4-2) and arm A QT4-1/QT4-3 benchmark results" && git push origin HEAD:main
```

## Stage 3 design

The question: does a timing-aware reward stop GRPO from learning the QT4-2 loophole, where an action scheduled too early still passes the official evaluator? One shared pool of SFT rollouts (8 samples at T=1.0 on each of the 24 QT4-2 training episodes in `data/train_q2`, seeds 3002-3032; zero query or home-config overlap with the benchmark, `results/leak_audit_train_q2.txt`) is scored three ways. Each scoring trains one adapter from the SFT checkpoint with arm A's recipe (lr 5e-5, beta 0.02, clip 0.2, 2 epochs, accumulation 2, KL early stop 0.1) and the same LoRA seed; each adapter is then benchmarked on the 50 QT4-2 episodes (greedy, stride 1).

| Array task | Arm | `REWARD` | Benchmark tag |
|---|---|---|---|
| 0 | D | `v2g`, early-gated v2: any goal scheduled more than 60 s early gives 0, else 1.5 St + 0.5 dense_v2 | `pb3D` |
| 1 | A | `bin`, outcome only (control) | `pb3A` |
| 2 | C | `v2`, timing-aware v2 as designed (S + 0.5 St + 0.5 dense_v2) | `pb3C` |

Babel trains on all 192 pool trajectories (`MAX_SEQ=192`). The Kaggle version (`scripts/kaggle/stage3_arm.ipynb`) keeps arm A's `MAX_SEQ=120` and samples its own pool, so all three arms in the report must come from one machine.

No embedding service is needed: the doc-search tool (`get_cluster_doc`) is never called by the SFT or arm-A policies on QT4 episodes (0 calls in every SFT and arm-A run under `results/episodes`).

## Babel hardening (follow-up, working notes)
Use `WANDB_ENTITY=idlproject WANDB_PROJECT=simuhome-rl WANDB_MODE=offline` before submission. Stage 3 training logs now live under `~/SimuHome/wandb` rather than compute-only storage. The pool must contain all 192 non-infrastructure trajectories with traces before any arm trains. Failed shards are moved aside and can be regenerated by resubmitting the pool job. All arms keep MAXLEN=14000; there is no per-arm OOM fallback. If memory fails, use a larger GPU or rerun all arms with a common documented limit. Task 3 (`--array=3`) is an optional Eq. 1 comparator; the primary Stage 3 design remains D/A/C. Benchmark completeness is checked before writing metrics; incomplete evaluations are not final report results. The existing QT4-2 Arm A result is 14/50, strict 0/50.
