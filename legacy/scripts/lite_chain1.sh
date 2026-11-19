#!/bin/bash
# Light SFT (random 32 expert episodes) + quick dev calibration (20 episodes, 4 shards).
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH; H=$HOME/SimuHome
while ! grep -q DONE ~/logs/gate.log 2>/dev/null; do sleep 30; done
pkill -f "[b]in/vllm serve"; sleep 10
python3 - <<'PY'
import random
L = open("data/sft4b.jsonl").read().splitlines(); random.Random(0).shuffle(L)
open("data/sft_lite.jsonl", "w").write("\n".join(L[:32]) + "\n")
PY
~/vllm-env/.venv/bin/python scripts/train_seq.py data/sft_lite.jsonl ckpt/lite ${LITE_EPOCHS:-1} ${LITE_LR:-1.5e-4} Qwen/Qwen3-4B > ~/logs/lite_train.log 2>&1
echo "[$(date +%T)] lite trained: $(tail -2 ~/logs/lite_train.log | head -1 | cut -c1-100)" >> ~/logs/lite.log
scripts/serve2.sh $H/ckpt/lite_merged lite 8001 0.85 || exit 1
for k in 1 2 3 4; do
  lo=$((3001+(k-1)*5)); seeds=$(seq -s, $lo $((lo+4)))
  SEEDS=$seeds QT=qt4-1 PORT=8001 specs/run_policy.sh litedev_qt4-1_s$k react feasible 0 0 data/dev lite 0.0 - 1 0 &
  sleep 4
done; wait
echo "[$(date +%T)] lite dev20: $(uv run python scripts/metrics.py litedev lite qt4-1 --epdir data/dev | head -1 | cut -c1-120)" >> ~/logs/lite.log
echo DONE >> ~/logs/lite.log
