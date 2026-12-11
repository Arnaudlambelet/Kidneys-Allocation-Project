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

## Run (always from this folder)
```bash
python -m pytest                                    # all tests (they print their values)
python -m pytest -m "not slow"                      # skip the slow learning tests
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
