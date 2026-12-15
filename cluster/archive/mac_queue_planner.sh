#!/bin/sh
# Planner study, wave by wave (most important first); the report is refitted after every wave.
# At most 5 cells at a time. Resumable: a cell whose CSV exists is skipped by scenarios.py.
cd "$(dirname "$0")/../kidneysim-integration"
PY=../kidneysim-ml/.venv/bin/python
LOG=../run-queue/planner_log.txt
run_wave() {
    echo "$(date '+%m-%d %H:%M:%S') wave $1 start ($(wc -l < results/planner/jobs_$1.txt) cells)" >> $LOG
    xargs -P 5 -L 1 sh results/planner/run_one.sh < results/planner/jobs_$1.txt
    $PY experiments/planner.py --report > results/planner/report_stdout.txt 2>&1
    echo "$(date '+%m-%d %H:%M:%S') wave $1 done, report refitted" >> $LOG
}
for w in 0a_naive_train 0b_naive_frozen 0c_naive_adaptive 1_best_response 2_best_response 3_best_response 4_replications; do
    run_wave $w
done
$PY experiments/planner.py --verify-jobs > results/planner/verify_stdout.txt 2>&1
run_wave 5_verify
run_wave 6_threshold
run_wave 7_bandit
echo "$(date '+%m-%d %H:%M:%S') planner all done" >> $LOG
