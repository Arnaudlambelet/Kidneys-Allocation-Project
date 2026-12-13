#!/bin/sh
# One cell: sh cluster/run_one.sh <scenarios.py arguments>. Logs exit status and seconds to
# results/cluster_progress.txt, errors to results/cluster_errors.txt. A cell whose CSV exists is skipped.
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
start=$(date +%s)
$PY -u experiments/scenarios.py "$@" > /dev/null 2>> results/cluster_errors.txt
status=$?
echo "$(date '+%m-%d %H:%M:%S') exit $status $(( $(date +%s) - start ))s $*" >> results/cluster_progress.txt
