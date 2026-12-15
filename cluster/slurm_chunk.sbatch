#!/bin/bash
# SLURM array (EPFL Jed, account cs-433): CHUNK cells of cluster/jobs/$BLOCK.txt per task. Usage in REPRODUCE.md.
#SBATCH --job-name=kidneysim
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --cpus-per-task=2
#SBATCH --mem=13900M
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/%x_%A_%a.out
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/slurm results/planner
cp cluster/jobs/planner_contexts.csv results/planner/contexts.csv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CHUNK=${CHUNK:-4}
first=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK + 1 ))
last=$(( first + CHUNK - 1 ))
JOBFILE=${JOBFILE:-cluster/jobs/$BLOCK.txt}     # a rerun list lives in results/ (ignored by git)
sed -n "${first},${last}p" "$JOBFILE" | while read -r line; do
    sh cluster/run_one.sh $line < /dev/null
done
