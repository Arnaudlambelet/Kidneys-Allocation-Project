# Learning patients and kidney allocation mechanisms

EPFL CS-433 Machine Learning, Project 2 (ML4Science), with Prof. Andrés Cristi's lab.
Authors: Jibril Sakhoné, Arnaud Lambelet. Supervisor: Ignacia Segura.

**Question.** When patients on a kidney waiting list learn when to decline an offer, which allocation
mechanisms keep declines from wasting kidneys, whatever the way patients learn?

We simulate a waiting list (Ashlagi, Jagadeesan & Qian's model, with kidneys that lose value at each
decline as in Segura's model), let four learning agents play the patients under seven mechanisms, and
check with a Bellman best reply whether what they reach is an equilibrium.

## Install
Python 3.9 to 3.12 (the results were produced with 3.9.6; check with `python3 --version`). With Python 3.13
or later the pinned versions of numpy and scipy have no prebuilt package and the installation fails.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
On Windows the first two lines are `python -m venv .venv` and `.venv\Scripts\activate`.
Libraries: numpy, pandas, scipy (simulation, tables, statistics), PyYAML (configuration), matplotlib
(figures), pytest (tests), PyTorch (the value-network learner only). Versions are pinned in
`requirements.txt`.

**Data.** There is no external data set: every world (patient and kidney arrivals, exits) is drawn by the
simulator from a seed, so all results can be regenerated from this repository alone.

## Check that everything works
The fast tests (141, ~5 min), every test with the slow learning tests (152, ~20 min), and every mechanism,
learner and check at a small scale (~10 min):
```bash
python -m pytest -m "not slow"
python -m pytest
python experiments/smoke_all.py
```

## One run
One cell = one learner trained under one mechanism in one market, evaluated on 5 worlds, with the
equilibrium checks (~4 min, ~9 min for the value network); saved in `results/demo/`:
```bash
python experiments/scenarios.py --eps 0.1 --eta-paper 1 --mechanism pi --agent best_response_q --out demo
```
Every command that produces a result of the report is listed in [REPRODUCE.md](REPRODUCE.md).

## Code organisation
```
configs/          YAML parameters: base.yaml (defaults), level0 (AJQ Example 1), level1 (+ deterioration)
kidneysim/
  config.py       reads the YAML files
  setting.py      draws one world from a seed (arrivals, exits, kidneys)
  engine.py       event-driven simulation: offers a kidney round by round
  mechanisms/     the order of offers (one file per mechanism)
  policies/       the patients' decision rules (one file per learner) and bellman.py (best reply)
  training.py     learning in rounds; evaluation on fresh worlds
  diagnostics.py  equilibrium checks: small group, whole type, agreement with Bellman
  metrics.py      every measure: welfare, waits, discards, cold ischemia time
  surrogate.py    ridge / logistic regression and cross-validation (plain numpy)
  theory.py       closed forms of the papers, used to validate the simulator
experiments/
  scenarios.py    one cell (the unit of every result)
  theory_checks.py  simulator against the papers
  planner.py      best mechanism per market, surrogate and its verification
  report_stats.py every table and figure of the report from the saved cells
  smoke_all.py    quick end-to-end check
cluster/          job lists (make_jobs.py), run_jobs.py (a list on one machine) and SLURM scripts for the full grids
report_results/   the tables and figures of the report
tests/            one file per module
```
`experiments/archive/`, `cluster/archive/` and `configs/archive/` hold earlier studies that the report
does not use.

## Mechanisms (`--mechanism`)
| Name | Rule |
|---|---|
| `fcfs` | longest wait asked first; the first acceptor gets the kidney |
| `batch` (`--batch-size 10`) | 10 patients asked at once |
| `oracle` | patients whose rule would accept are asked first (needs the rules: a benchmark) |
| `predictor` | same, with acceptance predicted by a logistic regression on observable data |
| `pi` | AJQ's Π: risky kidneys only to patients who never declined one |
| `random_order` | offers in random order |
| `lottery` (`--lottery-m 10`) | the first 10 patients in FCFS order, then random order |

## Learners (`--agent`)
| Name | File | What it learns |
|---|---|---|
| `tabular_q` | `policies/qlearning.py` | value of declining by wait, Monte Carlo targets |
| `value_network` | `policies/value_network.py` | the same targets fitted by a small MLP |
| `bandit` | `policies/bandit.py` | which rule "accept a risky kidney iff wait < X" to play (Hedge) |
| `best_response_q` | `policies/qlearning_best_response.py` | value of the best reply (off-policy, double Q) |

`policies/wait_table.py` is the base class of best-response Q. `policies/bellman.py` never plays: it
computes the best reply used by the equilibrium checks.

## Results and reproducibility
- Each result file starts with the exact command, the date, the git commit and whether the working tree
  had uncommitted changes. `report_stats.py` refuses cells from any other code version.
- The same seeds give the same worlds under every mechanism and learner (paired comparisons).
- The numbers of the report were computed on EPFL's Jed cluster at the tag `report-v2` (commit 8e09b0a),
  which their result files record; see [REPRODUCE.md](REPRODUCE.md). The commits after it change no
  computation (tables from incomplete results, messages, comments): 8 cells recomputed with the final code
  are identical.
