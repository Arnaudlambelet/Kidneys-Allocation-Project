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

## Run (always from this folder)
```bash
python -m pytest                                    # all tests (they print their values)
python run.py configs/level0_eq1.yaml --seed 0      # one simulation, saved to results/
python experiments/fixed_level0.py --quick          # simulation vs theory (level 0)
python experiments/learn_level0.py                  # patients learn their decisions
python experiments/bellman_level0.py                # equilibrium checks (Bellman best response)
python experiments/qlearn_level0.py                 # Q-learning patients vs Bellman

# Surrogate (ML): learn "settings -> outcomes at equilibrium" from many simulations
python experiments/run_surrogate.py --no-verify                          # level 0 (seconds)
python experiments/run_surrogate.py --config configs/sweep_level1.yaml   # level 1 (~1 min)

# Redo the sweeps (slow, resumable; outputs in results/)
python experiments/run_sweep.py --jobs 4                                       # level 0, 200 settings
python experiments/run_sweep.py --config configs/sweep_level1.yaml --jobs 4    # level 1, 120 settings
```
The surrogate reads the sweep CSVs (`results/sweep_level0.csv`, `results/sweep_level1.csv`):
run the sweeps first if they are not there.
