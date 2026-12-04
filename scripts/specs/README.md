# scripts/specs

Launchers around the SimuHome CLI (`simuhome eval-start`, `simuhome episode`). Each launcher fills in a template spec, writes a per-run YAML here (git-ignored) and starts the run.

- `run_policy.sh`: one evaluation or rollout run of a served model on a set of episode seeds (used for dev, benchmark and RL rollouts).
- `run_eval_splits.sh`: the full 50-episode benchmark on QT4-1/2/3 in 5 shards, rerunning episodes that hit infrastructure errors.
- `run_teacher.sh`, `teacher_test.yaml`: teacher-trace collection for SFT.
- `gen_ep.sh`, `run_gen.sh`: generation of new training episodes.
- `run_shard.sh`, `make_spec.sh`: older shard and spec helpers.
- `pilot_react_base.yaml`: the ReAct evaluation template every run starts from.

Results land in `experiments/<run_id>/<model>/` (git-ignored); finished runs are copied to `results/episodes/`.
