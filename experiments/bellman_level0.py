"""Level 0: which strategy profiles are equilibria? Bellman best response for each type.

    python experiments/bellman_level0.py                # 500 patients/year (about 2 min)

For four profiles (everyone accepts everything, AJQ equilibrium 1 and 2, learned patients):
  - V^pi(0): value of a new patient under the current policies; V*(0): under the best response
  - when the current policy and the best response accept a risky kidney
  - gain of one deviating patient (model, V*(0) - V^pi(0)) and of the whole type deviating
    (simulated, paired over the same worlds), both with 95% CI
  - agreement of the current policy with the best response on the probe grid (uniform and
    weighted by how often each situation is actually offered)
At an equilibrium both gains are about 0 and the agreement is about 100%.

Larger scales need too much memory for the offers log (16x more rows at 2000/year).
"""
import argparse
import sys
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import offer_data, backward, best_response
from kidneysim.training import train
from kidneysim.theory import level0_fluid_values
from kidneysim.diagnostics import (environment_batch, deviation_test, model_gain, probe_grid,
                                   path_weights, agreement, compare_values, accept_intervals)

ENV_SEEDS = [2000, 2001, 2002, 2003]   # estimate the environment
EVAL_SEEDS = [0, 1, 2, 3, 4]           # measure gains (paired)

# large-scale theory (AJQ Example 1): value of a new patient = welfare in the fluid limit
FLUID = level0_fluid_values(load_config("configs/level0.yaml"))
THEORY = {"accept everything": FLUID["accept_all"], "AJQ equilibrium 1": FLUID["eq1"],
          "AJQ equilibrium 2": FLUID["eq2"]}

parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=int, default=500, help="patients per year")
SCALE = parser.parse_args().scale


def scenario(name, config, policy=None, learn=False):
    p = rescale(load_config(config), SCALE)
    if policy:
        p.policy = policy
    mech, pols = make_mechanism(p), make_policies(p)
    if learn:
        train(p, mech, pols, rounds=30, per_round=2)
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    gains = model_gain(p, mech, pols, EVAL_SEEDS)

    print(f"\n=== {name} ({SCALE} patients/year) ===")
    print(f"{'type':<10}{'V^pi(0)':>8}{'V*(0)':>8}{'theory':>8}   {'current accepts risky':<24}"
          f"{'best response accepts risky':<30}{'gain, one patient':>19}{'gain, whole type':>19}"
          f"{'agree':>7}{'on-path':>9}")
    learned_vs_bellman = []
    for j, t in enumerate(p.patient_types):
        data = offer_data(batch, j, p)
        v_pi = backward(data, t.delta, accept="policy")[0]
        br = best_response(batch, j, p)
        grid = probe_grid(p, j)
        weights, _ = path_weights(data, grid)
        agree = agreement(pols[j], br, grid, weights)
        dev = deviation_test(p, mech, pols, j, br, EVAL_SEEDS).loc[f"welfare_{t.name}"]
        one = gains.loc[f"value_{t.name}"]
        theory = THEORY.get(name, {}).get(f"welfare_{t.name}")
        print(f"{t.name:<10}{v_pi:>8.3f}{br.V[0]:>8.3f}"
              f"{(f'{theory:.3f}' if theory else '-'):>8}   "
              f"{accept_intervals(pols[j], grid):<24}{accept_intervals(br, grid):<30}"
              f"{one['mean']:>+11.4f} +- {one['ci95']:.4f}{dev['mean']:>+11.4f} +- {dev['ci95']:.4f}"
              f"{agree['uniform']:>7.1%}{agree['on_path']:>9.1%}")
        if learn:
            learned_vs_bellman.append((t.name, compare_values(pols[j].V, br.V)))
    for type_name, (table, gap) in learned_vs_bellman:
        print(f"\n{type_name}: learned V(t) (a) vs Bellman V*(t) (b), mean |diff| on [0, 2) = {gap:.4f}")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    print("theory = large-scale value of a new patient (AJQ); the simulation is finite-size.")
    print("V*(0) is computed in the environment created by the current policies.")
    scenario("accept everything", "configs/level0.yaml", policy="accept_all")
    scenario("AJQ equilibrium 1", "configs/level0_eq1.yaml")
    scenario("AJQ equilibrium 2", "configs/level0_eq2.yaml")
    scenario("learned (start: accept every risky kidney)", "configs/level0.yaml",
             policy="learned", learn=True)
