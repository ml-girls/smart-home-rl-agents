#!/bin/bash
cd ~/SimuHome
for tag in tD tE tF tG; do
  sb=$(( 300 + $(printf "%d" "'${tag: -1}") ))
  for k in $(seq 1 12); do specs/run_teacher.sh $tag $k 0.7 $sb data/train_episodes 1001 25 & done
  wait
done
