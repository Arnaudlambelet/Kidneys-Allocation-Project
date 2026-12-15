#!/bin/sh
# After the planner queue: the best-response rerun of results/final, then the frozen-predictor test. 5 cells at a time.
cd "$(dirname "$0")/../kidneysim-integration"
LOG=../run-queue/planner_log.txt
until grep -q "planner all done" $LOG; do sleep 60; done
for w in predictor_source rerun predictor_frozen; do
    echo "$(date '+%m-%d %H:%M:%S') final_br $w start ($(wc -l < results/final_br/jobs_$w.txt) cells)" >> $LOG
    xargs -P 5 -L 1 sh results/final_br/run_one.sh < results/final_br/jobs_$w.txt
    echo "$(date '+%m-%d %H:%M:%S') final_br $w done" >> $LOG
done
echo "$(date '+%m-%d %H:%M:%S') final_br all done" >> $LOG
