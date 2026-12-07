"""Bellman best response, deviation tests and probe grid (step 8). 500 patients/year."""
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import offer_data, backward, best_response
from kidneysim.policies.fixed import accept_all, safe_only
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.training import train, evaluate
from kidneysim.metrics import aggregate
from kidneysim.theory import level0_fluid_values
from kidneysim.diagnostics import (environment_batch, deviation_test, model_gain, probe_grid,
                                   path_weights, agreement, compare_values, accept_intervals)

ENV_SEEDS = [2000, 2001, 2002, 2003]   # worlds used to estimate the environment
EVAL_SEEDS = [0, 1, 2, 3, 4]      # worlds used to measure gains (never used to estimate)
NAMES = ["healthy", "unhealthy"]


def setup(config, policy=None):
    """Level 0 at 500 patients/year (Bellman needs the offers log: memory)."""
    p = rescale(load_config(config), 500)
    if policy:
        p.policy = policy
    return p, make_mechanism(p), make_policies(p)


def show_gain(label, df, row):
    m, ci = df.loc[row, "mean"], df.loc[row, "ci95"]
    print(f"  {label:<44}{row:<20}{m:+.4f} +- {ci:.4f}")
    return m, ci


def test_backward_on_constant_rates():
    # hand-made environment: safe offers at rate s, risky at rate r, every wait, forever
    s, r, delta, w = 2.0, 3.0, 0.5, 0.05
    bins = np.arange(0, 40, w)
    n = len(bins)
    def data(nu):
        per_bin = 1000   # exposure 1000 years per bin -> 1000 s w safe offers, 1000 r w risky
        x = np.r_[np.ones(int(per_bin * s * w)), np.full(int(per_bin * r * w), nu)]
        return {"bins": bins, "bin_width": w, "exposure": np.full(n, per_bin * w),
                "off_bin": np.repeat(np.arange(n), len(x)), "off_x": np.tile(x, n),
                "off_risky": np.tile(x < 1, n), "off_accepted": np.ones(n * len(x), bool)}
    # refusing risky is optimal when nu < s / (s + delta) = 0.8
    V = backward(data(0.4), delta)[0]
    print(f"\n  nu = 0.4: V*(0) = {V:.4f}   theory s/(s+delta) = {s / (s + delta):.4f}")
    assert V == pytest.approx(s / (s + delta), abs=1e-3)
    # accepting is optimal when nu > (s + r nu) / (s + r + delta), e.g. nu = 0.95
    V = backward(data(0.95), delta)[0]
    theory = (s + r * 0.95) / (s + r + delta)
    print(f"  nu = 0.95: V*(0) = {V:.4f}   theory (s+r nu)/(s+r+delta) = {theory:.4f}")
    assert V == pytest.approx(theory, abs=1e-3)


def test_policy_value_matches_monte_carlo():
    # under accept_all, the model-based V^pi(t) must equal the Monte Carlo V(t) of LearnedThreshold
    p, mech, pols = setup("configs/level0.yaml", "accept_all")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    print()
    for j, name in enumerate(NAMES):
        V_pi = backward(offer_data(batch, j, p), p.patient_types[j].delta, accept="policy")
        mc = LearnedThreshold(j, p, step=1.0)
        mc.update(batch)
        table, gap = compare_values(mc.V, V_pi, waits=(0, 0.2, 0.4, 0.6), upto=0.6)
        print(f"  {name}: Monte Carlo V (a) vs model V^pi (b), mean |diff| on [0, 0.6) = {gap:.4f}")
        print(table.round(4).to_string(index=False))
        assert gap < 0.02


def test_best_response_value_at_equilibrium_1():
    # at an equilibrium the best response is the current policy: V*(0) = V^pi(0) = welfare.
    # The large-scale theory e^{-delta T} u is printed for reference only: at 500/year
    # T_risky is about 0.59 instead of 0.446 (knife-edge), and worlds vary a lot.
    p, mech, pols = setup("configs/level0_eq1.yaml")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    welfare = aggregate(evaluate(p, mech, pols, ENV_SEEDS))["mean"]   # same worlds
    theory = [level0_fluid_values(p)["eq1"][f"welfare_{name}"] for name in NAMES]
    print()
    for j, name in enumerate(NAMES):
        data = offer_data(batch, j, p)
        v_star = backward(data, p.patient_types[j].delta, accept="best")[0]
        v_pi = backward(data, p.patient_types[j].delta, accept="policy")[0]
        w = welfare[f"welfare_{name}"]
        print(f"  {name:<10} V*(0) = {v_star:.3f}   V^pi(0) = {v_pi:.3f}   "
              f"simulated welfare = {w:.3f}   large-scale theory {theory[j]:.3f}")
        assert v_star == pytest.approx(v_pi, abs=0.002)
        assert v_star == pytest.approx(w, rel=0.03)


def test_deviation_at_equilibrium_1_gains_nothing():
    p, mech, pols = setup("configs/level0_eq1.yaml")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    print()
    for j, name in enumerate(NAMES):
        br = best_response(batch, j, p)
        print(f"  {name}: best response accepts risky {accept_intervals(br, probe_grid(p, j))}")
        m, ci = show_gain(f"whole type deviates (eq. 1, {name})",
                          deviation_test(p, mech, pols, j, br, EVAL_SEEDS), f"welfare_{name}")
        assert abs(m) <= max(ci, 0.005)


def test_deviation_at_accept_everything_helps_healthy():
    p, mech, pols = setup("configs/level0.yaml", "accept_all")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    br = best_response(batch, 0, p)
    print(f"\n  healthy: best response accepts risky {accept_intervals(br, probe_grid(p, 0))}")
    m, ci = show_gain("whole type deviates (accept all, healthy)",
                      deviation_test(p, mech, pols, 0, br, EVAL_SEEDS), "welfare_healthy")
    assert m - ci > 0


def test_model_gain_at_equilibrium_1_is_zero():
    p, mech, pols = setup("configs/level0_eq1.yaml")
    df = model_gain(p, mech, pols, EVAL_SEEDS)
    print()
    for name in NAMES:
        m, ci = show_gain(f"one patient deviates (eq. 1, {name})", df, f"value_{name}")
        assert abs(m) < 0.01      # >= 0 by construction, so "about zero" means small


def test_model_gain_at_accept_everything_helps_healthy():
    p, mech, pols = setup("configs/level0.yaml", "accept_all")
    df = model_gain(p, mech, pols, EVAL_SEEDS)
    print()
    m, ci = show_gain("one patient deviates (accept all, healthy)", df, "value_healthy")
    assert m - ci > 0


def test_agreement_of_fixed_rules():
    p = load_config("configs/level0.yaml")
    grid = probe_grid(p, 0)
    out = agreement(accept_all(0, p), safe_only(0, p), grid)
    print(f"\n  accept_all vs safe_only: {out['uniform']:.2f} overall, {out['uniform_risky']:.2f} risky")
    assert out["uniform"] == 0.5 and out["uniform_risky"] == 0.0
    assert len(out["disagree"]) == grid["risky"].sum()
    # on-path weights: only risky offers counted -> they never agree
    weights = grid["risky"].astype(float)
    assert agreement(accept_all(0, p), safe_only(0, p), grid, weights)["on_path"] == 0.0


def test_learned_policy_agrees_with_bellman():
    p, mech, pols = setup("configs/level0.yaml", "learned")
    train(p, mech, pols, rounds=30, per_round=2)
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    print()
    for j, name in enumerate(NAMES):
        br = best_response(batch, j, p)
        grid = probe_grid(p, j)
        weights, covered = path_weights(offer_data(batch, j, p), grid)
        out = agreement(pols[j], br, grid, weights)
        print(f"  {name}: learned accepts risky {accept_intervals(pols[j], grid)}; "
              f"Bellman {accept_intervals(br, grid)}")
        print(f"    agreement: uniform {out['uniform']:.3f} (risky {out['uniform_risky']:.3f}), "
              f"on-path {out['on_path']:.4f} ({covered:.1%} of offers on the grid)")
        table, gap = compare_values(pols[j].V, br.V)
        print(f"    learned V (a) vs Bellman V* (b), mean |diff| on [0, 2) = {gap:.4f}")
        print(table.round(3).to_string(index=False))
        assert out["on_path"] >= 0.95
        assert gap < 0.05
