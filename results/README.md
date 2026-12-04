# results

Everything our runs produced: scores, per-episode agent traces, training data and training logs. The analysis scripts read these files by path, so nothing here is renamed or moved. File and folder names use the development labels; [../docs/method.md](../docs/method.md#names-used-in-this-repository) maps them to the names in the report.

## Folders

| Folder | Contents |
|---|---|
| [`analysis/`](analysis/) | Outputs of the offline analyses (timing audit, failure breakdown, significance tests, Stage 3) and the written findings behind every number in the report |
| [`episodes/`](episodes/) | One JSON per evaluated episode for every run below: the agent's full trace and the official score. Every analysis starts here |
| [`datasets/`](datasets/) | The SFT training records and the GRPO training records of Stages 1 and 2 |
| [`logs/`](logs/) | Console logs of the SFT and GRPO training runs |

## Scores per run: `metrics_<tag>.json`

Each file holds, per query type, the number of episodes evaluated, official successes `S`, strict successes `St`, the mean partial-credit reward `Rbar` with its components, and a 95% Wilson interval. They are written by `scripts/metrics.py`.

| Tags | Run | Used in the report |
|---|---|---|
| `pbase`, `psft4t` | Zero-shot Qwen3-4B and the SFT model on the 50-episode benchmark | Table 1 |
| `ps2A1`, `armA_babel_1`, `armA_babel_3` | Stage 2 model (iteration 1) on the benchmark: QT4-2 on Kaggle, QT4-1 and QT4-3 on Babel | Table 1 |
| `pb3A`, `pb3C`, `pb3D` | Stage 3 outcome-only, timing-aware and early-gated models on the QT4-2 benchmark | Table 1, Figure 3 |
| `pscr_sft_dev`, `pscr_basemodel_dev`, `pscr_r*_dev` | Stage 1: SFT, the base model and each recipe R0-R11 on the 80-episode dev set | Appendix dev table |
| `s2A1dev1`, `s2A1dev2`, `s2A1dev3` | Stage 2 dev success after each iteration | Figure 2c, appendix |
| `sft4b`, `rl4bi*dev`, `rl4bfinal`, `base_q4b` | Midway-era runs: SFT on expert traces with hand-written device rules (`sft4b`), GRPO on top of it (`rl4b*`) and a zero-shot base run (`base_q4b`) | Only `sft4b`, as the grey oracle row of Table 1 |
| `lite*`, `s3sft_dev` | Exploratory runs (a light-SFT study and an earlier dev evaluation of SFT); not used in the final report | - |

## Other files

| File | Contents |
|---|---|
| `s2A1_train_log.jsonl`, `pscr_train_log.jsonl`, `b3{A,C,D}_train_log.jsonl`, `pilot_move_log.jsonl` | Per-step GRPO statistics (policy loss, KL, clip fraction, entropy, tokens) for Stage 2, Stage 1, Stage 3 and the R11 pilot |
| `rl_recipe_stats.jsonl` | One line per GRPO dataset built: rollout pool, number of informative groups, pool success rate and the recipe settings |
| `pscreen.log` | Driver log of the Stage 1 screen |
| `RESULTS.md`, `wrong_time_examples.md` | Tables generated on the training machine during Stages 1 and 2 (dev results, and examples of successes at the wrong time). `RESULTS.md` uses the original plan's names: its "Stage 3" and "A / B / C" runs are not the Stage 3 of the report |
| `leak_audit.txt`, `leak_audit_train_q2.txt` | Leakage audit: no query, home or seed shared between SFT, RL, dev, Stage 3 training and benchmark episodes |
| `valid_dev_seeds.txt`, `valid_train_seeds.txt`, `valid_train_s3.txt`, `valid_subset.json` | QT4-1 seeds whose request, read literally, agrees with the target times, and the scores restricted to them |
