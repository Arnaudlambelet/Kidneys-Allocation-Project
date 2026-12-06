"""Bellman best response, Q-learning and the diagnostics (CLAUDE.md steps 8-9)."""
import numpy as np
from kidneysim.config import load_config, PatientType
from kidneysim.setting import make_instance
from kidneysim.engine import simulate, EXITED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import solve_values, Bellman
from kidneysim.policies.qlearning import QLearning, fill_unseen
from kidneysim.offers import exposure, available_offers
from kidneysim import diagnostics as dg, metrics


def test_solve_values_constant_offers():
    """Offers of value v at rate lam forever, exit rate delta: V = lam v / (lam + delta)."""
    lam, v, delta, w = 3.0, 0.8, 0.5, 0.05
    edges = np.arange(0, 2.0001, w)
    expo = np.full(len(edges) - 1, 100.0)                     # 100 patient-years per bin
    n = int(lam * 100)
    bins = np.repeat(np.arange(len(expo)), n)
    V = solve_values(edges, expo, bins, np.full(len(bins), v), delta)
    print(f"\n    V = {V[0]:.4f}, theory lam v / (lam + delta) = {lam * v / (lam + delta):.4f}")
    assert abs(V[0] - lam * v / (lam + delta)) < 1e-6


def test_solve_values_declines_bad_offers():
    """Offers worth 0.1 at waits < 1, a sure 1 at wait 1: waiting is worth exp(-delta (1 - t))."""
    w, delta = 0.05, 0.5
    edges = np.arange(0, 1.5001, w)
    expo = np.full(len(edges) - 1, 100.0)
    bins = np.concatenate([np.repeat(np.arange(20), 50), np.repeat(np.arange(20, 30), 100000)])
    vals = np.concatenate([np.full(1000, 0.1), np.full(1000000, 1.0)])
    V = solve_values(edges, expo, bins, vals, delta)
    print(f"\n    V(0) = {V[0]:.3f}, theory about exp(-0.5) = {np.exp(-0.5):.3f}")
    assert V[0] > 0.1 and abs(V[0] - np.exp(-delta * 1.0)) < 0.02


def test_exposure_counts_patient_years():
    p = load_config("configs/level0.yaml")
    p.lambda_p, p.lambda_s, p.lambda_r, p.horizon, p.warmup = 200, 80, 80, 20.0, 5.0
    inst = make_instance(p, 0)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(0))
    edges = np.arange(0, 30.0001, 0.05)
    total = exposure(inst, raw, p, None, edges).sum()
    direct = np.sum(np.maximum(raw["patients"]["end"] - np.maximum(inst.p_arrival, p.warmup), 0))
    assert abs(total - direct) < 1e-6 * direct


def test_bellman_matches_ajq_at_equilibrium_1():
    """At equilibrium-1 rules: healthy never accept a risky kidney, unhealthy accept one while
    wait < T_safe - ln(1/nu)/delta; nobody gains by deviating (model gain about 0)."""
    p = load_config("configs/level0_eq1.yaml")
    p.horizon, p.warmup = 40.0, 20.0
    rows, brs, batch = dg.deviation_test(p, make_mechanism(p), make_policies(p), seeds=(0, 1),
                                         simulate_gain=False)
    t_safe = np.mean([metrics.waits(i, r, p)[0] for i, r in batch])
    theory = t_safe - np.log(1 / 0.6) / 0.5
    print(f"\n    unhealthy threshold {brs[1].threshold():.2f} (theory {theory:.2f}); healthy {brs[0].threshold():.2f};"
          f" gains {rows[0]['model_gain']:.4f} / {rows[1]['model_gain']:.4f}")
    assert brs[0].threshold() == 0
    assert abs(brs[1].threshold() - theory) < 0.15
    assert abs(rows[0]["model_gain"]) < 0.005 and abs(rows[1]["model_gain"]) < 0.015


def test_healthy_gain_by_deviating_from_accept_all():
    p = load_config("configs/level0.yaml")
    p.horizon, p.warmup, p.policy = 40.0, 20.0, "accept_all"
    rows, _, _ = dg.deviation_test(p, make_mechanism(p), make_policies(p), seeds=(0,), simulate_gain=False)
    print(f"\n    healthy gain by deviating from 'accept everything': {rows[0]['model_gain']:.3f}")
    assert rows[0]["model_gain"] > 0.1


def test_available_offers_drop_the_rest_of_the_winning_round():
    """With batch offers, those after the winner in the winner's round could not get the kidney."""
    p = load_config("configs/level0_eq1.yaml")
    p.lambda_p, p.lambda_s, p.lambda_r, p.expiry_rounds, p.horizon, p.warmup = 200, 80, 80, 92, 20.0, 5.0
    p.mechanism, p.batch_size = "batch", 5
    inst = make_instance(p, 0)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(0))
    o = available_offers(raw, p)
    allo = raw["offers"]
    print(f"\n    offers shown {len(allo['kidney'])}, available {len(o['wait'])}")
    assert len(o["wait"]) < np.sum(allo["time"] > p.warmup)


def test_fill_unseen():
    q = np.array([np.nan, 0.3, np.nan, np.nan, 0.6, np.nan])
    assert np.allclose(fill_unseen(q), [0.3, 0.3, 0.6, 0.6, 0.6, 0.6])


def test_explorers_are_fixed_within_a_round():
    p = load_config("configs/level0.yaml")
    q = QLearning(0, p)
    ids = np.arange(100000)
    a, b = q.is_explorer(ids), q.is_explorer(ids)
    q.salt += 1
    c = q.is_explorer(ids)
    print(f"\n    share of explorers {a.mean():.3f} (asked 0.05); overlap with next round {np.mean(a & c) / a.mean():.3f}")
    assert np.array_equal(a, b) and abs(a.mean() - 0.05) < 0.005 and not np.array_equal(a, c)


def test_qlearning_learns_in_a_fixed_world():
    """A small learner type (5%) in a world of equilibrium-1 rules: Q-learning ends up with a
    welfare at least that of the fixed rules, and agrees with Bellman where it matters."""
    p = load_config("configs/level0.yaml")
    p.horizon, p.warmup = 40.0, 20.0
    p.patient_types = [PatientType("healthy", 0.475, 0.15, 0.4, policy="safe_only"),
                       PatientType("unhealthy", 0.475, 0.5, 0.6, policy="accept_all"),
                       PatientType("learner", 0.05, 0.5, 0.6, policy="qlearning")]
    mech, pols = make_mechanism(p), make_policies(p)
    pols[2].explorers = 0.2
    from kidneysim.training import train
    train(p, mech, pols, rounds=25, per_round=2)
    seeds = tuple(range(6))
    rows, brs, batch = dg.deviation_test(p, mech, pols, seeds=seeds, simulate_gain=False)
    grid = dg.probe_grid(p)
    m = dg.offered(p, batch, grid, 2) & dg.decisive(brs[2], grid, 2)
    agree = dg.agreement(pols[2], brs[2], grid, 2, mask=m)
    from kidneysim.policies.fixed import accept_all, safe_only
    other = []
    for rule in (accept_all(2, p), safe_only(2, p)):
        alt = list(pols); alt[2] = rule
        b = dg.simulate_batch(p, mech, alt, seeds, record_offers=False)
        other.append(np.mean([metrics.welfare(i, r, p, 2) for i, r in b]))
    print(f"\n    Q-learning welfare {rows[2]['welfare']:.3f} vs accept all {other[0]:.3f}, safe only {other[1]:.3f};"
          f" agreement with Bellman on decisive offered situations {agree:.3f} (n={m.sum()})")
    assert rows[2]["welfare"] >= max(other) - 0.01
    assert agree >= 0.85
