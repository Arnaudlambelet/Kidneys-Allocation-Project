#!/bin/bash
# SLURM job array, one cell per task. Submit from the repository root:
#   sbatch --array=1-$(wc -l < cluster/jobs/planner_7_bandit.txt) --export=ALL,BLOCK=planner_7_bandit cluster/slurm_block.sbatch
# Task i runs line i of cluster/jobs/$BLOCK.txt. Timings on a laptop core: median 1.5-2.5 min, max 12 min per
# cell; memory up to 2.5 GB on the Mac, but some cells were killed at 4 GB on the cluster (exit 137): 8 GB.
#SBATCH --job-name=kidneysim
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=results/slurm/%x_%A_%a.out
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/planner results/final_br results/slurm
cp cluster/jobs/planner_contexts.csv results/planner/contexts.csv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "cluster/jobs/$BLOCK.txt")
sh cluster/run_one.sh $line
