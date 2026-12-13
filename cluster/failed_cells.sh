#!/bin/sh
# Cells of a block that did not finish: lines of cluster/jobs/<block>.txt whose last exit status in
# results/cluster_progress.txt is not 0, or that never ran. Writes results/rerun_<block>.txt.
#   sh cluster/failed_cells.sh report_A_core
cd "$(dirname "$0")/.."
block=$1
out=results/rerun_$block.txt
# progress lines: "<date> <time> exit <status> <seconds>s <arguments>"
awk 'NR == FNR { if ($3 == "exit") { args = $0; sub(/^[^ ]+ [^ ]+ exit [^ ]+ [^ ]+ /, "", args); last[args] = $4 }; next }
     !($0 in last) || last[$0] != 0' results/cluster_progress.txt "cluster/jobs/$block.txt" > "$out"
echo "$(wc -l < "$out") cells to rerun in $out"
