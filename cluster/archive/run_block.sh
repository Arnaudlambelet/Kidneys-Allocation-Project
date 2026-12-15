#!/bin/sh
# One block on one machine: sh cluster/run_block.sh <block> [cells at a time]
#   e.g. sh cluster/run_block.sh planner_7_bandit 16
# A block = cluster/jobs/<block>.txt, one cell per line (arguments of experiments/scenarios.py).
cd "$(dirname "$0")/.."
block=$1; parallel=${2:-8}
mkdir -p results/planner results/final_br
cp cluster/jobs/planner_contexts.csv results/planner/contexts.csv
echo "$(date '+%m-%d %H:%M:%S') $block start ($(wc -l < cluster/jobs/$block.txt) cells)" >> results/cluster_progress.txt
xargs -P "$parallel" -L 1 sh cluster/run_one.sh < cluster/jobs/$block.txt
echo "$(date '+%m-%d %H:%M:%S') $block done" >> results/cluster_progress.txt
