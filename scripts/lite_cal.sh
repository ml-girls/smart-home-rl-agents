#!/bin/bash
# usage: lite_cal.sh N1 N2 ...  Train light SFT on N random expert episodes, dev-check on 20 QT4-1 episodes.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome
for N in "$@"; do
  pkill -f "[b]in/vllm serve"; sleep 10
  python3 -c "
import random
L = open('data/sft4b.jsonl').read().splitlines(); random.Random(0).shuffle(L)
open('data/sft_lite$N.jsonl', 'w').write('\n'.join(L[:$N]) + '\n')"
  ~/vllm-env/.venv/bin/python scripts/train_seq.py data/sft_lite$N.jsonl ckpt/lite$N 1 1.5e-4 Qwen/Qwen3-4B > ~/logs/lite${N}_train.log 2>&1
  echo "[$(date +%T)] lite$N trained: $(grep nll ~/logs/lite${N}_train.log | tail -1 | cut -c1-80)" >> ~/logs/lite.log
  scripts/serve2.sh $H/ckpt/lite${N}_merged lite$N 8001 0.85 || exit 1
  for k in 1 2 3 4; do
    lo=$((3001+(k-1)*5)); seeds=$(seq -s, $lo $((lo+4)))
    SEEDS=$seeds QT=qt4-1 PORT=8001 specs/run_policy.sh litedev${N}_qt4-1_s$k react feasible 0 0 data/dev lite$N 0.0 - 1 0 &
    sleep 4
  done; wait
  echo "[$(date +%T)] lite$N dev20: $(uv run python scripts/metrics.py litedev$N lite$N qt4-1 --epdir data/dev | head -1 | cut -c1-110)" >> ~/logs/lite.log
done
echo CALDONE >> ~/logs/lite.log
