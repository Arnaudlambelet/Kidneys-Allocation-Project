# Running the study on a cluster

Everything needed to run the surrogate and planner study and the final best-response grid on a cluster,
with the same cells, flags and seeds as the queue running on the Mac. Each cell writes its results under
`results/` with its own file name. Merging the cluster's results with the Mac's is therefore just copying
files over.

## 1. Install

The results were produced with Python 3.9.6.
```bash
git clone https://github.com/Arnaudlambelet/Kidneys-Allocation-Project.git
cd Kidneys-Allocation-Project
git checkout jibril/integration
python3.9 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Tests

The fast tests (about 5 minutes), then everything, including the slow tests:
```bash
.venv/bin/python -m pytest -q -m "not slow"
.venv/bin/python -m pytest -q
```

## 3. The study design

| File | What it is |
|---|---|
| `cluster/jobs/planner_contexts.csv` | The 120 Latin-hypercube context points (seed 2026): unhealthy share, risky share, s + r, eps, and the m and k drawn for each point |
| `cluster/jobs/<block>.txt` | One block of cells, one cell per line (the arguments of `experiments/scenarios.py`) |
| `experiments/planner.py` | Writes the planner job lists and the context points (`--jobs`, deterministic), and the report (`--report`) |
| `cluster/make_final_br_jobs.py` | Writes the three `final_br_*` job lists |
| `cluster/mac_queue_planner.sh`, `cluster/mac_queue_final_br.sh` | The Mac's queue: block order and 5 cells at a time. Kept for reference; their paths are the Mac's. |
| `configs/` | Model parameters (`base.yaml`, `level1.yaml`); each cell also saves its own YAML in `results/<out>/configs/` |

### Blocks

| Block | Cells | What it runs | Needs first |
|---|---|---|---|
| `planner_0a_naive_train` | 119 | best-response Q trained under fcfs, lottery m = 10 and batch k = 10 on points 0-39; trained policies saved | none |
| `planner_0b_naive_frozen` | 502 | the 0a policies frozen and evaluated under the other designs (naive planner) | 0a |
| `planner_0c_naive_adaptive` | 172 | the same designs with patients re-learning (adaptive planner) | none |
| `planner_1_best_response` | 272 | best-response Q, all 7 mechanisms, points 0-39 | none |
| `planner_2_best_response` | 263 | the same, points 40-79 | none |
| `planner_3_best_response` | 274 | the same, points 80-119 | none |
| `planner_4_replications` | 210 | points 0-9 with training seeds 3000 and 5000, and start refuse | none |
| `planner_6_threshold` | 272 | the threshold agent, all 7 mechanisms, points 0-39 | none |
| `planner_7_bandit` | 272 | the bandit agent, all 7 mechanisms, points 0-39 | none |
| `final_br_predictor_source` | 5 | the predictor trained against threshold learners, eps 0.1, 5 training seeds; the trained predictor is saved | none |
| `final_br_rerun` | 140 | best-response column of the final grid with Arnaud's Q-learning class: 7 mechanisms, eps 0.1 and 0.46, starts accept and refuse, training seeds 1000, 3000, 5000, 7000, 9000 | none |
| `final_br_predictor_frozen` | 10 | best-response Q learning under the frozen predictor of `final_br_predictor_source`, eps 0.1, both starts, 5 seeds | `final_br_predictor_source` |

The verification block (5 new contexts, the predicted best design vs FCFS) is not listed. It depends on
the surrogate fitted on blocks 1-4, so `planner.py --verify-jobs` writes it at the end on the Mac.

Cell durations on one laptop core:

| Cell type | Median | Max |
|---|---|---|
| best-response Q, trained | 2.5 min | 12 min |
| frozen (block 0b) | 10 s | 1 min |
| threshold | 1.5 min | 2.5 min |
| bandit | 1.5 min | 3.5 min |

Memory is up to 2.5 GB per cell. Each cell uses one core.

## 4. Run one block

On one machine, N cells at a time:

```bash
sh cluster/run_block.sh planner_7_bandit 16
```

With SLURM, one cell per array task:

```bash
B=planner_7_bandit
sbatch --array=1-$(wc -l < cluster/jobs/$B.txt) --export=ALL,BLOCK=$B cluster/slurm_block.sbatch
```

A block that needs another one first (see "Needs first"):

```bash
J=$(sbatch --parsable --array=1-5 --export=ALL,BLOCK=final_br_predictor_source cluster/slurm_block.sbatch)
sbatch --dependency=afterok:$J --array=1-10 --export=ALL,BLOCK=final_br_predictor_frozen cluster/slurm_block.sbatch
```

The SLURM script asks for 1 CPU, 4 GB and 45 minutes per task (`cluster/slurm_block.sbatch`); adapt the
partition or account to the cluster. Progress goes to `results/cluster_progress.txt`, one line per cell
with its exit status and seconds. Errors go to `results/cluster_errors.txt`, and SLURM logs to
`results/slurm/`.

## 5. Results and merging

- **Where results go:** each cell writes `results/<out>/<cell>.csv` (one row: every measure) and
  `<cell>.txt` (the printed table), where `<out>` is `planner` or `final_br`.
  - Trained cells also write `results/<out>/policies/<cell>.pkl`; block 0b reads them.
  - Learning mechanisms write `results/<out>/mechanisms/<cell>.pkl`; `final_br_predictor_frozen` reads them.
- **Resumable:** a cell whose CSV already exists is skipped, so a block can be resubmitted after a crash
  or a timeout.
- **Names are identical everywhere:** they depend only on the arguments, so the same cell has the same
  name on the Mac and on the cluster.

To merge, copy the cluster's results into the Mac's results without overwriting:

```bash
rsync -av --ignore-existing cluster:Kidneys-Allocation-Project/results/planner/  results/planner/
rsync -av --ignore-existing cluster:Kidneys-Allocation-Project/results/final_br/ results/final_br/
.venv/bin/python experiments/planner.py --report
```
The last command refits the surrogate and rewrites `results/planner/REPORT.md`.

## 6. Who runs what

| Machine | Blocks |
|---|---|
| Mac | `planner_0a`, `0b`, `0c`, `planner_1`, `2`, `3`, `planner_4_replications`, then the verification block |
| Cluster | `planner_6_threshold`, `planner_7_bandit`, `final_br_predictor_source`, `final_br_rerun`, `final_br_predictor_frozen` |

The Mac's queue reaches `planner_6` around 00:00 and `planner_7` around 01:30. If the cluster's CSVs are
copied in before then, the Mac skips those cells.

### Optional heavier runs, if the cluster is fast

These are new cells (new names) that extend the study without replacing anything.

| Run | Lines | Command |
|---|---|---|
| 3 training seeds per context (best response, blocks 1-3) | 2427 | `for s in 3000 5000; do sed "s/\$/ --train-seed $s/" cluster/jobs/planner_[123]_best_response.txt; done > cluster/jobs/extra_seeds.txt` |
| Start refuse everywhere (best response, blocks 1-3) | 809 | `sed 's/$/ --start refuse/' cluster/jobs/planner_[123]_best_response.txt > cluster/jobs/extra_refuse.txt` |
| Threshold and bandit on all 120 points | ~1600 | needs the threshold and bandit lines for points 40-119 added to `experiments/planner.py --jobs` |
| 240 context points | ~1100 | needs `N_POINTS = 240` in `experiments/planner.py`. A new hypercube is not a superset of the 120 points: run it in its own `--out` folder. |

Then submit them like any block, for example with `BLOCK=extra_seeds`. On the Mac, `planner.py --report`
uses the training-seed-1000 cells for the surrogate, and the other seeds for the noise estimate.

## 7. The report run (tag `report-v1`)

Every number in the report comes from this tag. Each result file's header must say
`commit: <report-v1 hash>` and `uncommitted changes: no`. So nothing may be added to the checkout except
under `results/` and `.venv/` (both ignored by git).

| Block | Cells | Content |
|---|---|---|
| `report_C_convergence` | 30 | 5 agents × fcfs, pi, fcfs_first_10, eps 0.1, 2 seeds, 100 rounds without early stopping (`--no-early-stop`); per round in `results/report_C/rounds/`: welfare, discards, mean abs(dV), frontier d*(wait) |
| `report_B_level0` | 100 | level 0 (eta 0, eps 0.46, FCFS), 5 agents × 2 starts × 10 seeds; checks, risky offers accepted per type, AJQ profile played and fluid-limit values |
| `report_A_core` | 1400 | 5 agents × 7 mechanisms × eps 0.1 and 0.46 × 2 starts × 10 seeds, with the checks |
| `report_D_market` | 2625 | 5 agents × 7 mechanisms × 25 markets (risky share × unhealthy share) × eps 0.1 × 3 seeds |
| `report_F_robustness` | 525 | 5 agents × 7 mechanisms × eps 0.1 × 5 seeds × 3 scenarios: decision noise 0.1; supply sd 0.2; blood groups (identical + crossmatch + permissible, donor-share patients) |
| `report_E_planner` | 1618 | value network and Q(lambda) on points 0-39, threshold and bandit on points 40-119 (`results/planner/`) |

The 5 agents are threshold, bandit, value network, Q(lambda) (`--agent qlearning`) and best-response Q
(`--agent qlearning --qlearning-target best_response`, Arnaud's class). `cluster/make_report_jobs.py`
writes the job lists.

On Jed (account cs-433, partition and qos `academic`, 7 GB per core, at most 1801 queued jobs per user),
4 cells per array task. The last three lines, run afterwards, list the failed cells (e.g. exit 137, memory) and
run them again with more memory:

```bash
B=report_A_core; N=$(wc -l < cluster/jobs/$B.txt)
sbatch --array=1-$(( (N + 3) / 4 ))%150 --export=ALL,BLOCK=$B,CHUNK=4 cluster/slurm_chunk.sbatch
sh cluster/failed_cells.sh $B
N=$(wc -l < results/rerun_$B.txt)
sbatch -c 5 --mem=34G --array=1-$N --export=ALL,BLOCK=$B,CHUNK=1,JOBFILE=results/rerun_$B.txt cluster/slurm_chunk.sbatch
```
