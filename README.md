# Kidneys-Allocation-Project
Simulation and reinforcement learning for congested kidney waiting lists with organ deterioration.

## Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run (always from this folder)
```bash
python -m pytest                                    # 52 tests
python run.py configs/level0_eq1.yaml --seed 0      # one simulation, saved to results/
python experiments/convergence_level0.py --quick    # simulation vs theory (level 0)
python experiments/learn_level0.py                  # patients learn their decisions
python experiments/bellman_qlearning.py --quick     # Bellman (optimal) vs Q-learning, ~5 min
python experiments/bellman_qlearning.py             # + every learner in the full game, ~35 min
python experiments/screening.py --level 1           # skip who would decline: FCFS vs batch vs oracle vs ML predictor
python experiments/screening.py --level 1 --noise 0 0.05 --selective-only --out results/screening_noise.txt  # + batch+ML, noisy decisions

# Surrogate (ML): learn "settings -> outcomes" from many simulations, then find the best eps
python experiments/run_surrogate.py --no-verify                          # level 0 (seconds)
python experiments/run_surrogate.py --config configs/sweep_level1.yaml   # level 1 (~1 min)
python experiments/run_surrogate.py --config configs/sweep_batch.yaml    # Swiss batch: how many patients per offer

# Redo the sweeps (slow; the results are already in results/)
python experiments/run_sweep.py --jobs 4                                 # level 0, 200 settings
python experiments/run_sweep.py --config configs/sweep_level1.yaml --jobs 4   # level 1, 120 settings
python experiments/run_sweep.py --config configs/sweep_batch.yaml --jobs 4    # Swiss batch, 120 settings
```
`results/sweep_level0.csv`, `sweep_level1.csv` and `sweep_batch.csv` already contain the simulated
settings, so the surrogate runs without redoing the sweeps.

Level 0 = AJQ Example 1 (no deterioration). Level 1 = the same with deterioration
(Segura): a kidney loses quality with each decline, kappa = exp(-eta * declines). See `CLAUDE.md` for the model, the code and the roadmap.

## Libraries
numpy, pandas, pyyaml, scipy, matplotlib, pytest, and **PyTorch** (>= 1.12, tested with 1.12.1;
https://pytorch.org) for the neural Q-learning (`kidneysim/nn.py`, `policies/qlearning_nn.py`)
and the policy gradient (`policies/policy_gradient.py`). PyTorch is imported only by these
learners: everything else runs without it.

## Push to a new GitHub branch
From this folder (not from another clone): `sh push_branch.sh` creates the branch
`surrogate-level1` on top of `main`, shows the changes and pushes only after you type `y`.
