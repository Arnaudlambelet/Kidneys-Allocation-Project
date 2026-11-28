"""Simulation vs theory, short version (about 20 s).
The full table is in experiments/convergence_level0.py."""
import numpy as np
import pytest
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate, KIDNEY_TRANSPLANTED, EXPIRED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies

SCALE = 2000      # patients per year
SEEDS = [0, 1]


def scaled(path=None):
    """Load a config at validation scale (s = r = 0.4, epsilon = 0.46)."""
    p = load_config(path)
    p.lambda_p, p.lambda_s, p.lambda_r = SCALE, 0.4 * SCALE, 0.4 * SCALE
    p.expiry_rounds = round(0.46 * SCALE)
    return p


def waits(p):
    """Mean wait before a safe / risky kidney, and share of risky kidneys discarded,
    averaged over SEEDS (kidneys arriving after the warm-up only)."""
    safe, risky, discard = [], [], []
    for seed in SEEDS:
        inst = make_instance(p, seed)
        raw = simulate(p, inst, make_mechanism(p), make_policies(p),
                       np.random.default_rng(seed), record_offers=False)
        k = raw["kidneys"]
        late = inst.k_arrival > p.warmup
        used = late & (k["outcome"] == KIDNEY_TRANSPLANTED)
        w = inst.k_arrival[used] - inst.p_arrival[k["recipient"][used]]
        safe.append(w[~inst.k_risky[used]].mean())
        risky.append(w[inst.k_risky[used]].mean() if inst.k_risky[used].any() else np.nan)
        discard.append((k["outcome"][late & inst.k_risky] == EXPIRED).mean())
    return np.mean(safe), np.mean(risky), np.mean(discard)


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
    theory = np.log(1 / 0.8) / 0.3              # ln(1/(s+r)) / delta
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
    show("one type, safe only", "wait (years)", safe, np.log(1 / 0.4) / 0.3)
    show("", "risky kidneys discarded", discard, 1)
    assert safe == pytest.approx(np.log(1 / 0.4) / 0.3, rel=0.05)   # ln(1/s) / delta
    assert discard == 1


def test_ajq_equilibrium_2():
    safe, risky, discard = waits(scaled("configs/level0_eq2.yaml"))
    print()
    show("AJQ equilibrium 2", "T_safe (years)", safe, 3.309)
    show("", "risky kidneys discarded", discard, 1)
    assert safe == pytest.approx(3.309, rel=0.03)
    assert discard == 1


def test_ajq_equilibrium_1():
    safe, risky, discard = waits(scaled("configs/level0_eq1.yaml"))
    print()
    show("AJQ equilibrium 1", "T_safe (years)", safe, 1.488)
    show("", "T_risky (years)", risky, 0.446)
    show("", "risky kidneys discarded", discard, 0)
    assert safe == pytest.approx(1.488, rel=0.05)
    # knife-edge case (0.451 vs 0.46 declines): converges slowly, looser bounds
    assert risky == pytest.approx(0.446, rel=0.25)
    assert discard < 0.05
