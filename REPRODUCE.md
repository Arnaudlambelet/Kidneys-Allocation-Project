# Reproducing the results of the report

Every command is run from the repository root, in the virtual environment of the README.
Each simulation **cell** is one call of `experiments/scenarios.py`: one learner trained under one
mechanism in one market (30 rounds of 2 simulated worlds of 50 years), then evaluated on 5 fresh
worlds (seeds 0-4) with the equilibrium checks. Its outputs go to `results/<out>/<cell>.csv` (one row,
every measure) and `<cell>.txt` (what it printed, headed by the command, the date, the git commit and
whether the working tree had uncommitted changes). A cell whose CSV exists is skipped, so every grid
can be stopped and resumed.

## 1. Check the installation (about 15 min)
The 141 fast tests, then 15 end-to-end checks (PASS / FAIL):
```bash
python -m pytest -m "not slow"
python experiments/smoke_all.py
```

## 2. Quick reproduction on a laptop (about 30 min on 4 recent cores)
The base case of the report (epsilon = 0.1, start "accept"): 7 mechanisms x 4 learners, one training seed.
The three commands write the job lists in `cluster/jobs/`, run the 28 cells 4 at a time, and build the tables.
`<hash>` is the commit of the code, printed by `git rev-parse --short HEAD` (`unknown` for a copy without Git).
```bash
python cluster/make_jobs.py
python cluster/run_jobs.py cluster/jobs/quick_base_case.txt --jobs 4
python experiments/report_stats.py --commit <hash> --results results
```
`results/report/core_summary.csv` then holds the welfare of each mechanism x learner with one seed; the
report averages 10 seeds (section 3). Compare `welfare_all` with the rows eps 0.1, start accept of
`report_results/core_summary.csv`: 27 of the 28 values are within 0.005 of the 10-seed mean; batch with
best-response Q, which is congested for some seeds only, gives 0.539 against 0.583.
`python experiments/theory_checks.py --level 0 --quick` gives the simulator-against-theory table in about 1 min
(3 seeds, 500 and 2000 patients per year). `run_jobs.py` works on Windows, macOS and Linux and logs each cell's
exit status and time in `results/cluster_progress.txt`. `report_stats.py` works on any subset
of the blocks: a block without cells, or with too few cells for one of its tables, is reported as such.

## 3. Every result of the report
| Result in the report | Block (`cluster/jobs/`) | Cells | Cell time (median) | Total |
|---|---|---|---|---|
| Simulator against AJQ's theory (fixed rules, 500 / 2000 / 8000 patients per year) | `python experiments/theory_checks.py --level 0` | - | - | ~20 min |
| Learners at level 0: both AJQ equilibria | `B_level0` | 80 | 2.3 min | 6 h |
| Convergence over 100 rounds | `C_convergence` | 24 | 11 min | 6 h |
| Base case: 4 learners x 7 mechanisms, eps 0.1 and 0.46, both starts, 10 seeds; Bellman checks; waits and CIT | `A_core` | 1120 | 3.8 min (value network 8.5) | 120 h |
| Frozen ML predictor (is the trap performative?), after block A | `H_frozen_predictor` | 20 | ~4 min | 1.5 h |
| Market maps: 25 market compositions, 3 seeds | `D_market` | 2100 | 3.9 min (8) | 220 h |
| Robustness: decision noise, supply shocks, blood groups, 5 seeds | `F_robustness` | 420 | 5.3 min (10) | 120 h |
| Expiry x deterioration: eps x eta, 3 seeds | `G_eps_eta` | 2100 | ~4 min | ~180 h |
| Planner, 120 markets: adaptive designs, replications | `E_planner_train` | 6358 | 3 min (7) | ~450 h |
| Planner: naive designs (rules frozen at one design) | `E_planner_frozen`, after the previous block | 2419 | 1 min | ~40 h |
| Yearly variability (supply sd 0.2, patient mix sd 0.3) on the planner's 120 markets, paired with the stable cells | `I_variability` | 3236 | ~3.5 min | ~190 h |
| Surrogate and its verification with yearly variability, once block I is complete | `python experiments/planner.py --report --out planner_var`; `python experiments/planner.py --verify-jobs --out planner_var --kidney-rate-sd 0.2 --patient-share-sd 0.3`, then `python cluster/run_jobs.py results/planner_var/jobs_5_verify.txt --jobs <cores>` | 30 | 3.5 min | 2 h |
| Surrogate verification at 5 new markets, once block E is complete (the surrogate is fitted on its cells) | `python experiments/planner.py --verify-jobs`, then `python cluster/run_jobs.py results/planner/jobs_5_verify.txt --jobs <cores>` | 30 | 3 min | 2 h |
| All tables and figures | `python experiments/report_stats.py --commit <hash> --results results` | - | - | ~1 min |

"Total" is the sum of the cell times on one core: the full set (about 1300 core-hours) runs on EPFL's
Jed cluster in about one night, with several hundred cells in parallel. Cells at eps = 0.46 with
batch and best-response Q can need up to 20 GB of memory.

**On a SLURM cluster** (EPFL Jed, account cs-433; adapt the `#SBATCH` lines of `cluster/slurm_chunk.sbatch`).
`failed_cells.sh` lists the cells that failed (e.g. out of memory) in `results/rerun_<block>.txt`; the last
command runs them again with more memory. The cluster scripts use `.venv/bin/python` (set `PY=...` otherwise).
```bash
python cluster/make_jobs.py
B=A_core; N=$(wc -l < cluster/jobs/$B.txt)
sbatch --array=1-$(( (N + 3) / 4 )) --export=ALL,BLOCK=$B,CHUNK=4 cluster/slurm_chunk.sbatch
sh cluster/failed_cells.sh $B
sbatch --array=1-$(wc -l < results/rerun_$B.txt) -c 5 --mem=34G \
    --export=ALL,BLOCK=$B,CHUNK=1,JOBFILE=results/rerun_$B.txt cluster/slurm_chunk.sbatch
```

**On a laptop**, any block: `python cluster/run_jobs.py cluster/jobs/<block>.txt --jobs <cores>`.

## 4. Code versions behind the numbers
- Every number of the report was computed on Jed at the tag `report-v2` (commit 8e09b0a): 17877 cells and the 60
  verification cells, about 1500 core-hours. The commits after it change no computation.
- An earlier run at the tag `report-v1` (commit 39486aa) covered blocks A, B, C, D, F and part of the planner with
  older command-line names (`--agent qlearning [--qlearning-target best_response]`, `--mechanism fcfs_random_0`,
  `--mechanism fcfs_first --fcfs-first 10`; job lists in `cluster/archive/report-v1_jobs/`). Its cells give the same
  tables to the last digit for these blocks. Its planner had tabular Q and the value network on 40 of the 120
  markets only, so the planner tables of these two learners differ.
- The value network uses PyTorch: on one machine its results are identical from run to run (and with 1 or 8
  threads), but floating-point rounding differs between processors, so a Mac (arm64) and the cluster (x86_64)
  differ slightly (welfare 0.6283 against 0.6278 in the cell checked). The other learners give the same numbers
  on both to the last digit.
- `report_stats.py --commit` takes every accepted commit: `--commit 8e09b0a 39486aa`.
- From a copy without Git (a ZIP, or Git not installed), every cell records `commit: unknown`: use
  `--commit unknown`.
- The surrogate's cross-validation folds follow the order of the cell files (sorted by name): with the older
  file names of `report-v1` the folds differ and the predicted gains of the oracle and the random order move by
  up to 0.1, which is the surrogate's own uncertainty (cross-validation error 0.07 to 0.10).
- Same seeds, same worlds: a training seed and the evaluation seeds 0-4 fix every arrival and exit, so all
  mechanisms and learners are compared on identical worlds.

## 5. Single runs
One simulation with fixed rules (tables in `results/`), one cell, and the list of every option (market, expiry
in hours, noise, blood groups...):
```bash
python run.py configs/level0_eq1.yaml --seed 0
python experiments/scenarios.py --eps 0.1 --eta-paper 1 --mechanism lottery --lottery-m 10 --agent bandit --out demo
python experiments/scenarios.py --help
```
