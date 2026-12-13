# Kidneys-Allocation-Project
Simulation and reinforcement learning for congested kidney waiting lists with organ deterioration.

Level 0 = Ashlagi, Jagadeesan & Qian (2025), Example 1 (safe and risky kidneys, FCFS).
Level 1 = the same with deterioration (Segura): a kidney loses quality with each decline,
kappa = exp(-eta * declines).

## Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Libraries
- numpy, pandas, scipy: simulation, tables, statistics (all models of `kidneysim/surrogate.py` are plain numpy).
- pyyaml: configuration files (`configs/`).
- matplotlib: figures.
- pytest: tests.
- scikit-learn: only the predictor study (`kidneysim/predictor.py`, `experiments/predictor.py`):
  logistic regression, MLP, grouped cross-validation, AUC and log-loss.
- torch (PyTorch): only the value-network agent (`kidneysim/policies/value_network.py`), the small
  MLP that learns the value of declining; its decisions run in numpy.

## Mechanisms and agents
- Mechanisms (`kidneysim/mechanisms/`): `fcfs`; `batch` (k patients per round); `oracle` and
  `predictor` screening (offer first to patients predicted to accept); `fcfs_then_random` (FCFS for the
  first q patients, then a fixed random order, `random_batch_size` patients per round in the random
  part); `pi` (AJQ's Pi: risky kidneys only to patients who never declined one).
- Agents (`kidneysim/policies/`): `learned` (threshold, Monte Carlo value of waiting), `qlearning`
  (afterstate value, Q(lambda = 1) targets), `bandit` (threshold arms, Hedge with replay or EXP3),
  `value_network` (QLearning's targets fitted by a small MLP), fixed rules; `bellman.py` is the best
  response used to check equilibria, `diagnostics.certify` runs every check.
- Measures (`kidneysim/metrics.py`): welfare, waits, discards, CIT, rounds, recipient rank (seniority),
  share of kidneys allocated in the random part.

## Check that everything works
```bash
python -m pytest -m "not slow"                      # fast tests (~5 min)
python -m pytest                                    # all tests, slow learning tests included
python experiments/smoke_all.py                     # one quick run per component, PASS / FAIL (~2 min)
python experiments/smoke_all.py --only agents lottery
```
`smoke_all.py` runs every mechanism with the threshold learner, every agent under FCFS with the
equilibrium checks, Bellman and the small-group test at AJQ's equilibrium 1, the predictor, a small
surrogate sweep, nu drawn per patient and the lottery with its fairness measures, at a small scale.

## Run (always from this folder)
```bash
python run.py configs/level0_eq1.yaml --seed 0      # one simulation, saved to results/

# Theory: does the simulator match the papers?
python experiments/theory_checks.py --level 0 --quick   # fixed strategies vs AJQ (level 0)
python experiments/theory_checks.py --level 1           # Segura's stopping rule (level 1)

# Agents: what do learning patients reach, and is it an equilibrium?
python experiments/agents.py --agent all --level 0      # threshold, qlearning, bandit, fixed profiles
python experiments/agents.py --agent all --level 1
python experiments/agents.py --agent bandit --level 0 --start refuse --details
python experiments/agents.py --agent all --level 0 --scale 2000

# Profiles: where is the tipping point between the uncongested and the congested list?
python experiments/profiles.py --scale 2000 --shares 0 0.05 0.1 0.5

# Surrogate (ML): learn "settings -> outcomes at equilibrium" from many simulations
python experiments/run_surrogate.py --no-verify                          # level 0 (seconds)
python experiments/run_surrogate.py --config configs/sweep_level1.yaml   # level 1 (~1 min)

# Value network: QLearning's targets, W(wait, delta, nu) learned by an MLP; compared with qlearning
python experiments/value_network.py --level 0          # per-type and shared network, both starts
python experiments/value_network.py --level 1

# Predictor (ML): learn P(accept | delta, nu, wait, d, risky) from logged offers (level 1, FCFS)
python experiments/predictor.py --quick                                   # ~1 min (full: ~5 min)

# nu drawn per patient: does a value of waiting that depends on nu help?
python experiments/nu_per_patient.py --level 1

# Scenario grid: one cell = one setting (expiry, deterioration, mechanism, agent, market), learned,
# then certified (outcomes, regime per world, small-group gain); resumable, merged by --summary
python experiments/scenarios.py --eps 0.1 --eta-paper 1 --mechanism batch10                 # one cell
python experiments/scenarios.py --cit-max 36 --eta-paper 1 --mechanism pi                   # expiry in hours
python experiments/scenarios.py --eps 0.46 --mechanism fcfs_first --fcfs-first 10 --random-batch-size 5
python experiments/scenarios.py --eps 0.1 --mechanism oracle --agent qlearning --train-seed 3000 \
    --risky-share 0.3 --unhealthy-share 0.7 --out market                                  # market setting
python experiments/scenarios.py --summary --out market --cells "*" --summary-name summary    # merge cells
python experiments/plot_scenarios.py                 # welfare and discards against eps, per eta

# Blood-group (ABO) and crossmatch compatibility (compatibility.py; off by default): one cell, then figures
python experiments/scenarios.py --eps 0.46 --eta-paper 1 --mechanism fcfs --scale 2000 --abo-rule identical --crossmatch --permissible --out compatibility
python experiments/plot_compatibility.py               # summary table and figures of results/compatibility/

# Redo the sweeps (slow, resumable; outputs in results/)
python experiments/run_sweep.py --jobs 4                                       # level 0, 200 settings
python experiments/run_sweep.py --config configs/sweep_level1.yaml --jobs 4    # level 1, 120 settings
```
Every experiment saves what it printed in `results/<script>/<name>.txt`, headed by the exact
command, the date, the git commit and whether the working tree had uncommitted changes; an older
file of the same name is moved to `results/archive/` first. The surrogate reads the sweep CSVs
(`results/sweep_level0.csv`, `results/sweep_level1.csv`): run the sweeps first if they are not there.
