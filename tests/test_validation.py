"""Simulation vs theory, short version (about 20 s).
The full table is in experiments/theory_checks.py --level 0."""
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.output import make_tables
from kidneysim.metrics import summarize, aggregate
from kidneysim.theory import fcfs_wait, level0_fluid_values

SCALE = 2000      # patients per year
SEEDS = [0, 1]
FLUID = level0_fluid_values(load_config("configs/level0.yaml"))   # AJQ Example 1, fluid limit


def scaled(path=None):
    """Load a config at validation scale (s = r = 0.4, epsilon = 0.46)."""
    return rescale(load_config(path), SCALE)


def waits(p):
    """Mean wait before a safe / risky kidney, and share of risky kidneys discarded,
    averaged over SEEDS (see kidneysim/metrics.py for the conventions)."""
    runs = []
    for seed in SEEDS:
        inst = make_instance(p, seed)
        raw = simulate(p, inst, make_mechanism(p), make_policies(p),
                       np.random.default_rng(seed), record_offers=False)
        runs.append(summarize(make_tables(raw, inst, p), p))
    m = aggregate(runs)["mean"]
    return m["wait_safe"], m["wait_risky"], m["discard_risky"]


def show(test, label, simulated, theory):
    """One readable line per check (visible with pytest -s, on by default in pytest.ini)."""
    print(f"    {test:<26} {label:<26} simulated {simulated:>7.3f}   theory {theory:>7.3f}")


def one_type(policy, delta=0.3):
    p = scaled()
    p.horizon, p.warmup, p.policy = 30, 15, policy
    p.patient_types[0].delta = delta
    return p


def test_one_type_accept_all():
    p = one_type("accept_all")
    safe, risky, discard = waits(p)
    theory = fcfs_wait(p.patient_types, (p.lambda_s + p.lambda_r) / p.lambda_p)   # ln(1/(s+r)) / delta
    print()
    show("one type, accept all", "wait (years)", safe, theory)
    show("", "risky kidneys discarded", discard, 0)
    assert safe == pytest.approx(theory, rel=0.05)
    assert risky == pytest.approx(theory, rel=0.05)
    assert discard == 0


def test_one_type_safe_only():
    p = one_type("safe_only")
    safe, risky, discard = waits(p)
    print()
    theory = fcfs_wait(p.patient_types, p.lambda_s / p.lambda_p)                  # ln(1/s) / delta
    show("one type, safe only", "wait (years)", safe, theory)
    show("", "risky kidneys discarded", discard, 1)
    assert safe == pytest.approx(theory, rel=0.05)
    assert discard == 1


def test_ajq_equilibrium_2():
    safe, risky, discard = waits(scaled("configs/level0_eq2.yaml"))
    print()
    theory = FLUID["eq2"]["wait_safe"]                                              # 3.309
    show("AJQ equilibrium 2", "T_safe (years)", safe, theory)
    show("", "risky kidneys discarded", discard, 1)
    assert safe == pytest.approx(theory, rel=0.03)
    assert discard == 1


def test_ajq_equilibrium_1():
    safe, risky, discard = waits(scaled("configs/level0_eq1.yaml"))
    print()
    theory = FLUID["eq1"]                                     # T_safe 1.488, T_risky 0.446
    show("AJQ equilibrium 1", "T_safe (years)", safe, theory["wait_safe"])
    show("", "T_risky (years)", risky, theory["wait_risky"])
    show("", "risky kidneys discarded", discard, 0)
    assert safe == pytest.approx(theory["wait_safe"], rel=0.05)
    # knife-edge case (0.451 vs 0.46 declines): converges slowly, looser bounds
    assert risky == pytest.approx(theory["wait_risky"], rel=0.25)
    assert discard < 0.05
