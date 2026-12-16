# Reproducing the results of the report

Every command is run from the repository root, in the virtual environment of the README.
Each simulation **cell** is one call of `experiments/scenarios.py`: one learner trained under one
mechanism in one market (30 rounds of 2 simulated worlds of 50 years), then evaluated on 5 fresh
worlds (seeds 0-4) with the equilibrium checks. Its outputs go to `results/<out>/<cell>.csv` (one row,
every measure) and `<cell>.txt` (what it printed, headed by the command, the date, the git commit and
whether the working tree had uncommitted changes). A cell whose CSV exists is skipped, so every grid
can be stopped and resumed.

## 1. Check the installation (about 15 min)
```bash
python -m pytest -m "not slow"          # 140 tests
python experiments/smoke_all.py         # 15 end-to-end checks, PASS / FAIL
```

## 2. Quick reproduction on a laptop (about 30 min on 4 recent cores)
The base case of the report (epsilon = 0.1, start "accept"): 7 mechanisms x 4 learners, one training seed.
```bash
python cluster/make_jobs.py                                   # writes the job lists in cluster/jobs/
xargs -P 4 -L 1 sh cluster/run_one.sh < cluster/jobs/quick_base_case.txt
python experiments/report_stats.py --commit $(git rev-parse --short HEAD) --results results
```
`results/report/core_summary.csv` then holds the welfare of each mechanism x learner with one seed; the
report averages 10 seeds (section 3). `run_one.sh` uses `.venv/bin/python` (set `PY=...` otherwise) and
logs each cell's exit status and time in `results/cluster_progress.txt`. `report_stats.py` works on any subset
of the blocks: a block without cells, or with too few cells for one of its tables, is reported as such.

## 3. Every result of the report
| Result in the report | Block (`cluster/jobs/`) | Cells | Cell time (median) | Total |
|---|---|---|---|---|
| Simulator against AJQ's theory (fixed rules, 500 / 2000 / 8000 patients per year) | `python experiments/theory_checks.py --level 0` | - | - | ~8 min |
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
| Surrogate and its verification with yearly variability, once block I is complete | `python experiments/planner.py --report --out planner_var`; `python experiments/planner.py --verify-jobs --out planner_var --kidney-rate-sd 0.2 --patient-share-sd 0.3`, then run `results/planner_var/jobs_5_verify.txt` | 30 | 3.5 min | 2 h |
| Surrogate verification at 5 new markets, once block E is complete (the surrogate is fitted on its cells) | `python experiments/planner.py --verify-jobs`, then run `results/planner/jobs_5_verify.txt` | 30 | 3 min | 2 h |
| All tables and figures | `python experiments/report_stats.py --commit <hash> --results results` | - | - | ~1 min |

"Total" is the sum of the cell times on one core: the full set (about 1300 core-hours) runs on EPFL's
Jed cluster in about one night, with several hundred cells in parallel. Cells at eps = 0.46 with
batch and best-response Q can need up to 20 GB of memory.

**On a SLURM cluster** (EPFL Jed, account cs-433; adapt the `#SBATCH` lines of `cluster/slurm_chunk.sbatch`):
```bash
python cluster/make_jobs.py
B=A_core; N=$(wc -l < cluster/jobs/$B.txt)
sbatch --array=1-$(( (N + 3) / 4 )) --export=ALL,BLOCK=$B,CHUNK=4 cluster/slurm_chunk.sbatch
sh cluster/failed_cells.sh $B          # cells that failed (e.g. out of memory) -> results/rerun_A_core.txt
sbatch --array=1-$(wc -l < results/rerun_$B.txt) -c 5 --mem=34G \
    --export=ALL,BLOCK=$B,CHUNK=1,JOBFILE=results/rerun_$B.txt cluster/slurm_chunk.sbatch
```

**On a laptop**, any block: `xargs -P <cores> -L 1 sh cluster/run_one.sh < cluster/jobs/<block>.txt`.

## 4. Code versions behind the numbers
- Blocks A, B, C, D, F and the planner were computed at the tag `report-v1` (commit 39486aa), whose
  command-line names were older (`--agent qlearning [--qlearning-target best_response]`,
  `--mechanism fcfs_random_0`, `--mechanism fcfs_first --fcfs-first 10`); the exact job lists of that run are
  in `cluster/archive/report-v1_jobs/`. The current names were checked on base-case cells: same numbers
  to the last digit for tabular Q, the bandit and best-response Q. The value network uses PyTorch: on one
  machine its results are identical from run to run (and with 1 or 8 threads), but floating-point rounding
  differs between processors, so a Mac (arm64) and the cluster (x86_64) differ slightly (welfare 0.6283
  against 0.6278 in the cell checked).
- `report_stats.py --commit` takes every accepted commit: `--commit 39486aa <hash of the final tag>`.
- From a copy without Git (e.g. a ZIP), every cell records `commit: unknown`: use `--commit unknown`
  (and replace `$(git rev-parse --short HEAD)` by `unknown` in section 2).
- The surrogate verification of the report used predictions made when about half of the batch and lottery cells
  of block E existed (the others were added for the naive planner). Refitted on all cells, the predicted gains
  of these two families move by up to 0.06 and the five recommended mechanisms stay the same (a lottery with
  m = 0 is the random order: identical cells).
- Same seeds, same worlds: a training seed and the evaluation seeds 0-4 fix every arrival and exit, so all
  mechanisms and learners are compared on identical worlds.

## 5. Single runs
```bash
python run.py configs/level0_eq1.yaml --seed 0     # one simulation with fixed rules, tables in results/
python experiments/scenarios.py --eps 0.1 --eta-paper 1 --mechanism lottery --lottery-m 10 --agent bandit --out demo
python experiments/scenarios.py --help             # every option (market, expiry in hours, noise, blood groups...)
```
