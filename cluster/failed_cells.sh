#!/bin/sh
# Cells of cluster/jobs/<block>.txt that failed or never ran -> results/rerun_<block>.txt (sh cluster/failed_cells.sh A_core)
cd "$(dirname "$0")/.."
block=$1
out=results/rerun_$block.txt
# progress lines: "<date> <time> exit <status> <seconds>s <arguments>"
awk 'NR == FNR { if ($3 == "exit") { args = $0; sub(/^[^ ]+ [^ ]+ exit [^ ]+ [^ ]+ /, "", args); last[args] = $4 }; next }
     !($0 in last) || last[$0] != 0' results/cluster_progress.txt "cluster/jobs/$block.txt" > "$out"
echo "$(wc -l < "$out") cells to rerun in $out"
