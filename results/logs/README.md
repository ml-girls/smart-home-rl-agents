# results/logs

Console output of the training runs on the original single-GPU machine: model loading, token counts, and the loss, KL and clip fraction printed at each step. The same per-step numbers are also in machine-readable form in `../*_train_log.jsonl`.

| File | Run |
|---|---|
| `sft4b_paper_train.log` | SFT of Qwen3-4B on the teacher trajectories |
| `pscr_r*_train.log` | Stage 1: the one-update GRPO run of each recipe |
| `pilot_move_train.log`, `pilot_move.out` | The R11 pilot with the larger update ("movement recipe") |
| `s2A1i1_train.log` to `s2A1i3_train.log` | Stage 2: the GRPO update of each on-policy iteration |
| `queue_ab.out` | Driver log of the job queue that ran the base benchmark and Stage 2 |
