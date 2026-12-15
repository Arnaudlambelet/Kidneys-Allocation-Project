#!/bin/bash
# Several blocks on one node, one after the other, CELLS cells at a time (for clusters that give
# whole nodes, e.g. GPU partitions: the code uses CPUs only). Submit from the repository root:
#   sbatch --export=ALL,BLOCKS="report_C_convergence report_B_level0 report_A_core report_D_market report_F_robustness report_E_planner" cluster/node_blocks.sbatch
# Memory: 8 GB per cell (some cells were killed at 4 GB), so CELLS <= memory of the job / 8 GB.
#SBATCH --job-name=kidneysim-report
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm/%x_%j.out
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/slurm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CELLS=${CELLS:-$SLURM_CPUS_PER_TASK}
for b in $BLOCKS; do
    sh cluster/run_block.sh "$b" "$CELLS"
done
