#!/bin/bash
# Exploration gate: SFT policy at T=1, G=4 rollouts on 20 train episodes per QT; then group-variance stats.
cd ~/SimuHome; export PATH=$HOME/.local/bin:$PATH
for q in 2 3; do
  seeds=$(ls data/train_qt$q | sed -E "s/.*seed_([0-9]+).json/\1/" | sort -n | head -20 | paste -sd, -)
  for j in 1 2 3 4; do
    SEEDS=$seeds QT=qt4-$q PORT=8001 specs/run_policy.sh gateq${q}_j$j react feasible 0 0 data/train_qt$q sft 1.0 $((900+q*10+j)) 50 1 &
    sleep 4
  done
done; wait
for q in 2 3; do
  for tt in 0 1; do echo "qt4-$q RTIME=$tt: $(QT=qt4-$q RTIME=$tt uv run python scripts/build_rl4b.py data/gate_q${q}_t$tt.jsonl gateq${q}_j sft data/train_qt$q 4 0.5 2>&1 | tail -1)" >> ~/logs/gate.log; done
done
echo DONE >> ~/logs/gate.log
