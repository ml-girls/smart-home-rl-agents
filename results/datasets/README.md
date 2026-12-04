# results/datasets

Training records, one JSON line per agent turn. Each line has the conversation so far (`messages`), the agent's next output (`response`, the part that is trained), the episode's request (`query`) and a weight `adv`: 1.0 for supervised fine-tuning, or the turn's GRPO advantage for reinforcement learning.

| File | Contents |
|---|---|
| `sft_v2.jsonl` | The 122 successful teacher (gpt-oss-120b) trajectories used for SFT |
| `pscr_r0_base.jsonl` to `pscr_r10_baseinit.jsonl` | Stage 1: one GRPO dataset per recipe, all built from the same SFT rollout pool (R0 outcome-only baseline, R1 partial credit, R2 alternative normalisation, R3a/R3b KL weight, R4 higher clip, R5 dynamic sampling, R6 curriculum, R7 exploration, R8 success bonus, R9 per-turn credit, R10 RL from the base model) |
| `s2A1i1.jsonl`, `s2A1i2.jsonl`, `s2A1i3.jsonl` | Stage 2: the outcome-only GRPO dataset of each on-policy iteration |

The Stage 3 datasets are in `data/` (`b3A/b3C/b3D.jsonl`) because the cluster job reads them from there.
