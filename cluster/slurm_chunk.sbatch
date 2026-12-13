#!/bin/bash
# SLURM job array on Jed (account cs-433), CHUNK cells per task, run one after the other. Submit from the
# repository root, e.g. for a block of N cells with CHUNK = 4 and at most 150 tasks running at once:
#   sbatch --array=1-$(( (N + 3) / 4 ))%150 --export=ALL,BLOCK=report_A_core,CHUNK=4 cluster/slurm_chunk.sbatch
# Jed allows 1801 queued jobs per user (array tasks count one by one), hence the chunks.
# Memory: Jed gives 7 GB per core; most cells need under 4 GB, some 12-15 GB, so 2 cores and 13.9 GB (the 7000 MB per core limit) per
# task; failed cells (e.g. exit 137, memory) are listed by cluster/failed_cells.sh and rerun with
# JOBFILE=results/rerun_<block>.txt and 5 cores, 34 GB (sbatch -c 5 --mem=34G ...).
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
