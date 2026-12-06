"""Level 1 (step 10): deterioration. Learning patients vs Segura's predictions.

Segura, "Organ Allocation Mechanisms and the Strategic Rejection of Donated Kidneys":
  - Prop. 2(a): when to accept does not depend on nu;
  - Prop. 2(b): sicker patients (higher delta) accept earlier, i.e. kidneys that
    accumulated more declines (more deteriorated);
  - Lemma 2: safe kidneys are allocated fresh, at the top of the list.
"""
import numpy as np
from kidneysim.config import load_config, PatientType
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.sweep import base_params, apply_inputs
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train
from kidneysim import metrics


def test_decision_rule_with_deterioration():
    p = load_config("configs/level1.yaml")
    p.eta = 0.1                                           # per round, large to see it
    pol = LearnedThreshold(1, p, step=1.0)                # unhealthy, nu = 0.6
    pol.V[:] = 0.3
    # accept iff u * exp(-0.1 d) >= 0.3: safe up to d = ln(1/0.3)/0.1 = 12.04, risky up to ln(2)/0.1 = 6.93
    obs = {"risky": np.array([False, False, True, True]), "nu": np.full(4, 0.6),
           "d": np.array([12, 13, 6, 7]), "wait": np.full(4, 0.5)}
    assert list(pol.decide(obs, np.random.default_rng(0))) == [True, False, True, False]
    assert pol.max_rounds(False, 0.5) == 12 and pol.max_rounds(True, 0.5) == 6
    # without deterioration: safe always, risky iff nu >= V (level 0 rule)
    p.eta = 0.0
    pol0 = LearnedThreshold(1, p)
    pol0.V[:] = 0.3
    obs["d"] = np.array([100, 100, 100, 100])
    assert list(pol0.decide(obs, np.random.default_rng(0))) == [True, True, True, True]


def learn(types, s, r, eta, eps=2.0, seed_eval=(0, 1)):
    """Small level-1 world (200 patients/year): patients learn, then are evaluated frozen."""
    sweep = {"base_config": "configs/level1.yaml", "scale": 200, "horizon": 30, "warmup": 15,
             "policy": "learned"}
    p = base_params(sweep)
    p.patient_types = types
    p = apply_inputs(p, {"s": s, "r": r, "eta": eta, "eps": eps})
    mech, policies = make_mechanism(p), make_policies(p)
    train(p, mech, policies, rounds=20, per_round=2, patience=3, min_rounds=8)
    batch = []
    for s_ in seed_eval:
        inst = make_instance(p, s_)
        batch.append((inst, simulate(p, inst, mech, policies, np.random.default_rng(s_),
                                     record_offers=False)))
    return p, batch, policies


def mean_over(batch, f):
    return np.nanmean([f(inst, raw) for inst, raw in batch])


def decliners_world(a, b, eta=3.0):
    """Risky kidneys only. The first group never accepts one (they stand for patients who wait
    for something else, like the healthy waiting for safe kidneys in AJQ), so kidneys travel
    down the list and deteriorate before reaching types A and B, who learn when to accept."""
    types = [PatientType("decliners", 0.3, 1.0, 0.0, policy="safe_only"),
             PatientType("A", 0.35, *a), PatientType("B", 0.35, *b)]
    return learn(types, s=0.0, r=0.5, eta=eta, eps=3.0)


def accepted_declines(p, batch, policies, waits=(0.2, 0.4, 0.6)):
    """For types A and B: the learned rule (most declines, in mass units, after which a kidney is
    still accepted, at a few waits) and what happened (mean declines before acceptance)."""
    rule = [np.array([policies[j].max_rounds(True, w) for w in waits]) / p.lambda_p for j in (1, 2)]
    seen = [mean_over(batch, lambda i, raw: metrics.rounds_to_accept(i, raw, p, j, risky=True))
            / p.lambda_p for j in (1, 2)]
    return rule, seen


def test_nu_does_not_change_when_patients_accept():
    """Prop. 2(a): types that differ only in nu (0.4 vs 0.8) accept the same kidneys."""
    p, batch, policies = decliners_world(a=(0.5, 0.4), b=(0.5, 0.8))
    rule, seen = accepted_declines(p, batch, policies)
    print(f"\n    rule, max declines accepted at wait 0.2/0.4/0.6:  nu 0.4 -> {np.round(rule[0], 3)}"
          f",  nu 0.8 -> {np.round(rule[1], 3)}")
    print(f"    declines before acceptance: nu 0.4 -> {seen[0]:.3f}, nu 0.8 -> {seen[1]:.3f}   (theory: equal)")
    assert np.all(np.abs(rule[0] - rule[1]) <= 0.15 * np.maximum(rule[0], rule[1]))
    assert abs(seen[0] - seen[1]) < 0.1 * max(seen)


def test_sicker_patients_accept_more_deteriorated_kidneys():
    """Prop. 2(b): same nu, higher delta -> at the same wait, accepts kidneys declined more often."""
    p, batch, policies = decliners_world(a=(0.3, 0.6), b=(1.0, 0.6))
    rule, seen = accepted_declines(p, batch, policies)
    print(f"\n    rule, max declines accepted at wait 0.2/0.4/0.6:  delta 0.3 -> {np.round(rule[0], 3)}"
          f",  delta 1.0 -> {np.round(rule[1], 3)}")
    print(f"    declines before acceptance: delta 0.3 -> {seen[0]:.3f}, delta 1.0 -> {seen[1]:.3f}"
          f"   (theory: sicker accept more declined kidneys)")
    assert np.all(rule[1] > rule[0])
    assert seen[1] > seen[0]


def test_safe_kidneys_go_fresh_at_the_top():
    """Lemma 2: with deterioration, safe kidneys are still accepted with no prior decline."""
    p, batch, _ = learn(load_config("configs/level1.yaml").patient_types, s=0.4, r=0.4, eta=3.0, eps=0.46)
    d_safe = mean_over(batch, lambda i, raw: metrics.rounds_to_accept(i, raw, p, risky=False))
    disc_safe = mean_over(batch, lambda i, raw: metrics.discard_rate(i, raw, p, risky=False))
    print(f"\n    safe kidneys: mean declines before acceptance {d_safe:.3f}, discarded {100 * disc_safe:.1f}%"
          f"   (theory: 0 and 0%)")
    assert d_safe == 0 and disc_safe == 0
