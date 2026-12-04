#!/bin/bash
# Pull new runs from the preetika branch (old outputs/ layout or new results/ layout) into this layout and rerun every analysis on all benchmark runs.
# usage (repo root, on main): scripts/analysis/analyze_all.sh [--no-sync]
# Kaggle A-vs-C run: tar xzf ac_state.tgz -C /tmp/ac && rsync -a /tmp/ac/SimuHome/experiments/ results/episodes/ && scripts/analysis/analyze_all.sh --no-sync
# Benchmark tags: pbase (zero-shot), psft4t (SFT), ps2A1 / ps2B1 / ps2C1 (GRPO arms, replicate 1), ps2A2 / ps2B2 (replicate 2),
# armA_babel_1 / armA_babel_3 (arm A on QT4-1 / QT4-3, Babel), pb3D / pb3A / pb3C (Stage 3 arms, Babel; results pushed to main, so use --no-sync after git pull).
# Writes results/analysis/{bench_timing,bench_failures}_*, paired tests and figures; prints the tables.
set -e
PY=${PY:-python}; PLOT=${PLOT:-python3}; A=results/analysis; E=results/episodes
if [ "$1" != "--no-sync" ]; then
  git fetch -q origin preetika
  tmp=$(mktemp -d); git archive origin/preetika $(git ls-tree --name-only origin/preetika outputs results) | tar -x -C "$tmp"  # old layout had outputs/
  [ -d "$tmp/outputs/experiments" ] && rsync -a "$tmp/outputs/experiments/" $E/
  [ -d "$tmp/outputs/data" ] && rsync -a "$tmp/outputs/data/" results/datasets/
  [ -d "$tmp/outputs/logs" ] && rsync -a "$tmp/outputs/logs/" results/logs/
  rsync -a --exclude analysis "$tmp/results/" results/; rm -rf "$tmp"
fi
name() { case $1 in pbase) echo base;; psft4t) echo sft;; ps2A1) echo armA;; ps2B1) echo armB;; ps2C1) echo armC;; ps2A2) echo armA2;; ps2B2) echo armB2;; psabA) echo abA;; psabC) echo abC;; armA_babel_1|armA_babel_3) echo armA;; pb3D) echo b3D;; pb3A) echo b3A;; pb3C) echo b3C;; esac; }  # bash 3 safe
args=(); labels=()
for t in pbase psft4t ps2A1 ps2B1 ps2C1 ps2A2 ps2B2 psabA psabC armA_babel_1 armA_babel_3 pb3D pb3A pb3C; do
  ls -d $E/${t}_qt4-*/* >/dev/null 2>&1 || continue
  args+=("$(name $t)=$E/${t}_qt4-*/*"); [[ " ${labels[*]} " == *" $(name $t) "* ]] || labels+=("$(name $t)")
done
echo "runs: ${labels[*]}"
$PY scripts/timing_audit.py --out $A/bench_timing "${args[@]}"; echo
$PY scripts/analysis/failure_taxonomy.py --out $A/bench_failures "${args[@]}"; echo
for m in S St; do
  for l in "${labels[@]}"; do [ "$l" = sft ] || [ "$l" = base ] || { echo "## $m: sft vs $l"; $PY scripts/analysis/paired_stats.py $A/bench_timing_episodes.csv sft $l --metric $m; }; done
done
for p in "armA armB" "armA armC" "armB armC" "abA abC" "armA abA" "b3A b3D" "b3A b3C" "b3C b3D" "armA b3A"; do set -- $p
  [[ " ${labels[*]} " == *" $1 "* && " ${labels[*]} " == *" $2 "* ]] && for m in S St; do echo "## $m: $1 vs $2"; $PY scripts/analysis/paired_stats.py $A/bench_timing_episodes.csv $1 $2 --metric $m; done
done
$PLOT scripts/analysis/plot_timing.py hist $A/bench_timing_episodes.csv $A/hist_bench_qt4-2.png --qt qt4-2 --labels base,sft
$PLOT scripts/analysis/plot_timing.py failures $A/bench_failures_episodes.csv $A/failures_bench.png --labels base,sft
echo "figures in $A/"
