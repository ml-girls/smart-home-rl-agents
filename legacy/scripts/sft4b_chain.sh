#!/bin/bash
# After baselines and expert traces finish: SFT Qwen3-4B on diversified expert traces, then evaluate on QT4-1/2/3.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome
while [ ! -f ~/logs/evalsplits_base_q4b.done ]; do sleep 30; done
while [ "$(pgrep -fc "[o]racle_traces.py")" != "0" ]; do sleep 20; done
uv run python scripts/build_sft.py data/sft4b.jsonl "traces/oracle2_*.jsonl" >> ~/logs/sft4b.log 2>&1
pkill -f "[b]in/vllm serve"; sleep 10
[ -f ckpt/sft4b_merged/config.json ] || ~/vllm-env/.venv/bin/python scripts/train_seq.py data/sft4b.jsonl ckpt/sft4b ${SFT_EPOCHS:-1} ${SFT_LR:-1.5e-4} Qwen/Qwen3-4B > ~/logs/sft4b_train.log 2>&1
echo "[$(date +%T)] sft4b trained" >> ~/logs/sft4b.log
scripts/serve2.sh $H/ckpt/sft4b_merged sft4b 8001 0.85 || exit 1
specs/run_eval_splits.sh sft4b sft4b 8001
echo "[$(date +%T)] sft4b eval done" >> ~/logs/sft4b.log
echo DONE > ~/logs/sft4b.done
