"""Level 1 validated (step 10): deterioration, explorers, pooled Bellman, Segura's stopping rule.

Fast tests use hand-made data. Tests marked slow train patients (run them with
python -m pytest -m slow; skip them with -m "not slow").
"""
from types import SimpleNamespace
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.engine import TRANSPLANTED, EXITED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.qlearning import QLearning
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.policies.bellman import offer_data, backward, best_response, BellmanPolicy
from kidneysim.training import train, evaluate
from kidneysim.diagnostics import (environment_batch, small_group_deviation, probe_grid,
                                   path_weights, acceptance_boundary, patients_per_bin)
from kidneysim.theory import stopping_position

EVAL_SEEDS = [0, 1, 2, 3, 4]
ENV_SEEDS = [2000, 2001, 2002, 2003]


# ---------------------------------------------------------------- policies and diagnostics

def test_qlearning_stops_only_when_W_settles_with_deterioration():
    p = load_config("configs/level1.yaml")                  # eta > 0
    pol = QLearning(1, p)
    old = pol.state()
    pol.W[:] += 0.05                     # boundary on d moves, accepts_risky() stays the same
    assert (pol.accepts_risky() == QLearning(1, p).accepts_risky()).all()
    assert pol.changed(old)
    assert not pol.changed(pol.state())
    p.eta = 0.0                                             # level 0: only accepts_risky counts
    pol0 = QLearning(1, p)
    old0 = pol0.state()
    pol0.W[:] = 0.05
    assert not pol0.changed(old0)


@pytest.mark.parametrize("learner", [LearnedThreshold, QLearning])
def test_explorers_decline_only_late(learner):
    p = load_config("configs/level1.yaml")
    p.explorers = 0.05
    pol = learner(1, p)
    pol.V = pol.W = np.zeros(300)        # the rule alone would accept everything
    pol.explore_from = 0.6               # the type usually gets its kidney at 0.6 years
    n = 20000
    rng = np.random.default_rng(0)
    obs = {"patient": np.arange(n), "risky": rng.random(n) < 0.5, "nu": np.full(n, 0.6),
           "d": rng.integers(0, 3, n), "wait": np.where(np.arange(n) % 2, 0.3, 0.9)}
    acc = pol.decide(obs, rng)
    fresh_safe = ~obs["risky"] & (obs["d"] == 0)
    early, late = obs["wait"] < 0.6, obs["wait"] >= 0.6
    print(f"\n  {learner.__name__}: explorers 5% from wait 0.6: declined {(~acc[early]).mean():.3f} "
          f"of the offers before, {(~acc[late & ~fresh_safe]).mean():.3f} after (fresh safe: "
          f"{(~acc[fresh_safe]).mean():.3f})")
    assert acc[early].all()                                 # before explore_from: the rule
    assert acc[fresh_safe].all()                            # explorers still take fresh safe kidneys
    assert 0.03 < (~acc[late & ~fresh_safe]).mean() < 0.07  # about 5% of the patients explore
    assert (pol.decide(obs, rng) == acc).all()              # same patients every time
    pol.set_mode("eval")
    assert pol.decide(obs, rng).all()                       # no exploration when evaluated
    pol.set_mode("train")
    del obs["patient"]
    assert pol.decide(obs, rng).all()                       # no patient id: no explorers


def test_explorers_start_at_the_usual_acceptance_wait_and_fade():
    p = load_config("configs/level1.yaml")
    p.explorers, p.explorers_decay = 0.05, 0.8
    pol = LearnedThreshold(1, p, step=1.0)
    assert pol.explore_from == np.inf                       # no data yet: nobody explores
    t0 = p.warmup + 1
    # unhealthy transplanted after 0.2, 0.6 and 1.0 years; the others are ignored
    inst = SimpleNamespace(p_type=np.array([1, 1, 1, 1, 0]), p_arrival=np.full(5, t0))
    raw = {"patients": {"end": t0 + np.array([0.2, 0.6, 1.0, 0.1, 0.1]),
                        "status": np.array([TRANSPLANTED] * 3 + [EXITED, TRANSPLANTED]),
                        "utility": np.array([0.5, 0.5, 0.5, 0.0, 1.0])}}
    pol.update([(inst, raw)])
    assert pol.explore_from == pytest.approx(0.6)
    assert pol.explorers == pytest.approx(0.04)


def test_pooled_offer_data_uses_every_type_valued_with_its_own_nu():
    p = load_config("configs/level1.yaml")
    p.eta = 0.0
    t0 = p.warmup + 1
    inst = SimpleNamespace(p_type=np.array([0, 1]), p_arrival=np.array([t0, t0]))
    raw = {"patients": {"end": np.array([t0 + 1.0, t0 + 0.5]),
                        "status": np.array([TRANSPLANTED, EXITED])},
           "offers": {"patient": np.array([0, 1]), "wait": np.array([0.9, 0.2]),
                      "risky": np.array([True, True]), "nu": np.array([0.4, 0.6]),
                      "d": np.array([3, 1]), "accepted": np.array([True, False])}}
    own = offer_data([(inst, raw)], 1, p)
    pooled = offer_data([(inst, raw)], 1, p, pooled=True)
    assert own["exposure"].sum() == pytest.approx(0.5) and len(own["off_x"]) == 1
    assert pooled["exposure"].sum() == pytest.approx(1.5) and len(pooled["off_x"]) == 2
    assert (pooled["off_x"] == 0.6).all()                   # the healthy's offer, valued by the unhealthy
    assert list(pooled["offer_declines"]) == [3, 1]


def test_path_weights_and_acceptance_boundary_with_several_d():
    p = load_config("configs/level1.yaml")
    p.eta = 0.1
    data = {"bins": np.arange(0, 1, 0.05), "bin_width": 0.05,
            "off_bin": np.array([2, 2, 2, 3]), "off_risky": np.array([True, True, True, False]),
            "offer_declines": np.array([0, 1, 5, 0])}
    grid = probe_grid(p, 1, waits=np.array([0.125, 0.175]), d=np.array([0, 4]))
    weights, covered = path_weights(data, grid)
    on = {(r, d, w): x for r, d, w, x in zip(grid["risky"], grid["d"], grid["wait"], weights)}
    assert on[(True, 0, 0.125)] == 2 and on[(True, 4, 0.125)] == 1   # d 0, 1 -> 0; d 5 -> 4
    assert on[(False, 0, 0.175)] == 1 and covered == 1
    # V = 0.3: accept u exp(-0.1 d) >= 0.3, i.e. safe up to d = 12, risky (nu 0.6) up to d = 6
    grid = probe_grid(p, 1, waits=np.array([0.1, 0.6]), d=np.arange(0, 20))
    boundary = acceptance_boundary(BellmanPolicy(np.full(300, 0.3), 0.05, p.eta), grid)
    assert (boundary["safe"] == 12).all() and (boundary["risky"] == 6).all()


def test_stopping_position_on_hand_numbers():
    # eta * patients <= delta * width: 0.01 * [30, 20, 10, 5] <= 0.5 * 0.2 = 0.1 from bin 2
    per_bin = np.array([30, 20, 10, 5])
    assert stopping_position(per_bin, 0.2, 0.01, 0.5) == pytest.approx(0.4)
    # expiry: kidneys reach a bin once fewer than 20 patients are ahead (bins 2 and 3: 15)
    assert stopping_position(per_bin, 0.2, 0.01, 0.5, expiry_rounds=16) == pytest.approx(0.4)
    assert stopping_position(per_bin, 0.2, 0.01, 0.9, expiry_rounds=16) == pytest.approx(0.4)
    assert stopping_position(per_bin, 0.2, 0.01, 1.6) == 0.0
    assert stopping_position(per_bin, 0.2, 0.01, 0.1) == np.inf


# ---------------------------------------------------------------- Segura's rule, exact case

def fluid_offer_data(density, rate, nu, eta, bin_width=0.05, max_wait=8.0, exposure=10.0):
    """Bellman input that satisfies the theory's assumptions: `density(t)` patients per year
    of wait, every one of them declines, so a kidney reaching wait t has been declined by the
    patients ahead of t (deterministic); risky offers arrive at a constant `rate` per year."""
    bins = np.arange(0, max_wait, bin_width)
    n = len(bins)
    per_bin = density(bins + bin_width / 2) * bin_width
    ahead = np.cumsum(per_bin[::-1])[::-1] - per_bin / 2      # patients ahead, middle of the bin
    count = int(round(rate * exposure))
    value = nu * np.exp(-eta * ahead)
    data = {"bins": bins, "bin_width": bin_width, "exposure": np.full(n, exposure),
            "off_bin": np.repeat(np.arange(n), count), "off_x": np.repeat(value, count),
            "off_accepted": np.zeros(n * count, bool)}
    return data, per_bin, value


def bellman_stop(density, rate, nu, eta, delta):
    """Where the Bellman rule (accept iff value >= V(wait)) first accepts, and the rule's position."""
    data, per_bin, value = fluid_offer_data(density, rate, nu, eta)
    accept = np.flatnonzero(value >= backward(data, delta))
    stop = data["bins"][accept[0]] if len(accept) else np.inf
    return stop, stopping_position(per_bin, data["bin_width"], eta, delta)


def test_bellman_follows_segura_stopping_rule_with_constant_density():
    # constant density: quality improves at the constant rate eta * n = 1 per year of waiting,
    # so a patient waits for a fresh kidney if delta < 1 and accepts at once if delta > 1
    eta, density = 0.002, (lambda t: np.where(t < 3, 500.0, 0.0))
    print()
    for delta, expected in [(0.9, 3.0), (1.1, 0.0)]:
        for rate in [20, 200, 5000]:
            stop, rule = bellman_stop(density, rate, 0.6, eta, delta)
            print(f"  delta {delta}, offers {rate:>4}/year: Bellman accepts from {stop:.2f}, rule {rule:.2f}")
            assert rule == pytest.approx(expected)
            assert abs(stop - expected) <= 0.3 + 1e-9
        assert abs(stop - expected) <= 0.05 + 1e-9                 # many offers: within one bin


def test_bellman_follows_segura_stopping_rule_with_decaying_density():
    # density 500 e^{-t}: k'/k = eta * 500 e^{-t}, stop at tau* = ln(eta * 500 / delta)
    eta, density = 0.002, (lambda t: 500.0 * np.exp(-t))
    print()
    stops = {}
    for delta in [0.3, 0.5, 0.8]:
        tau = np.log(eta * 500 / delta)
        by_rate = [bellman_stop(density, rate, 0.6, eta, delta)[0] for rate in [20, 200, 5000]]
        rule = bellman_stop(density, 5000, 0.6, eta, delta)[1]
        nu_low = bellman_stop(density, 5000, 0.4, eta, delta)[0]
        print(f"  delta {delta}: tau* {tau:.3f}, rule {rule:.2f}, Bellman at 20/200/5000 offers per "
              f"year: {np.round(by_rate, 2)}, with nu 0.4: {nu_low:.2f}")
        assert abs(rule - tau) <= 0.05
        assert by_rate[-1] == pytest.approx(rule, abs=0.05 + 1e-9)   # many offers: the rule
        assert np.all(np.diff(by_rate) >= -1e-9)                     # fewer offers: accept earlier
        assert nu_low == by_rate[-1]                                 # nu does not matter (Prop. 2a)
        stops[delta] = by_rate[-1]
    assert stops[0.3] > stops[0.5] > stops[0.8]                      # sicker stop earlier (Prop. 2b)


# ---------------------------------------------------------------- Segura in the simulator (slow)

def risky_only(policy, a, b):
    """Risky kidneys only, decliners on top; types A and B get (delta, nu) = a and b."""
    p = load_config("configs/level1_risky_only.yaml")
    p.policy = policy
    for j, (delta, nu) in [(1, a), (2, b)]:
        p.patient_types[j].delta, p.patient_types[j].nu = delta, nu
    mech, pols = make_mechanism(p), make_policies(p)
    train(p, mech, pols, rounds=20, per_round=2)
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    return p, pols, batch


def boundaries(policy, p, j, waits=(0.1, 0.2, 0.4, 0.6)):
    grid = probe_grid(p, j, waits=np.array(waits) + 0.025, d=np.arange(0, p.expiry_rounds + 1, 2))
    return acceptance_boundary(policy, grid)["risky"].values


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["learned", "qlearning"])
def test_sicker_patients_accept_more_declined_kidneys(policy):
    """Segura Prop. 2(b): at equal nu, delta 1.0 accepts kidneys declined more often than 0.3."""
    p, pols, batch = risky_only(policy, (0.3, 0.6), (1.0, 0.6))
    print()
    for name, rule in [("learned", lambda j: pols[j]),
                       ("pooled Bellman", lambda j: best_response(batch, j, p, pooled=True))]:
        healthier, sicker = boundaries(rule(1), p, 1), boundaries(rule(2), p, 2)
        print(f"  {policy}, {name}: d-boundary at waits 0.1/0.2/0.4/0.6: delta 0.3 {healthier}, "
              f"delta 1.0 {sicker}   (theory: sicker accept more declined kidneys)")
        assert np.all(sicker > healthier)


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["learned", "qlearning"])
def test_nu_does_not_change_when_patients_accept(policy):
    """Segura Prop. 2(a): at equal delta, nu 0.4 and 0.8 accept the same kidneys."""
    p, pols, batch = risky_only(policy, (0.5, 0.4), (0.5, 0.8))
    print()
    for name, rule in [("learned", lambda j: pols[j]),
                       ("pooled Bellman", lambda j: best_response(batch, j, p, pooled=True))]:
        low, high = boundaries(rule(1), p, 1), boundaries(rule(2), p, 2)
        print(f"  {policy}, {name}: d-boundary at waits 0.1/0.2/0.4/0.6: nu 0.4 {low}, nu 0.8 {high}"
              f"   (theory: equal)")
        assert np.all(np.abs(low - high) <= 4)          # two grid steps of 2 rounds


# ---------------------------------------------------------------- level 1: equilibrium (slow)

@pytest.fixture(scope="module")
def level1():
    """Both learners at level 1 (500 patients/year), from "accept everything", without and
    with 5% explorers: {(policy, explorers): (params, mechanism, policies)}."""
    out = {}
    for explorers in [0.0, 0.05]:
        for policy in ["learned", "qlearning"]:
            p = rescale(load_config("configs/level1.yaml"), 500)
            p.policy, p.explorers = policy, explorers
            mech, pols = make_mechanism(p), make_policies(p)
            train(p, mech, pols, rounds=30, per_round=2)
            out[(policy, explorers)] = (p, mech, pols)
    return out


@pytest.mark.slow
def test_without_explorers_learning_misses_the_safe_route(level1):
    """Finding: without exploration both learners settle where the unhealthy accept deteriorated
    risky kidneys. A small group waiting for a fresh safe kidney gains a lot, but the Bellman
    best response from the type's own offers cannot see it (no unhealthy patient waits that
    long); pooling the offers of every type finds it."""
    p, mech, pols = level1[("learned", 0.0)]
    _, _, qpols = level1[("qlearning", 0.0)]
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    same = small_group_deviation(p, mech, pols, 1, pols[1], EVAL_SEEDS)
    own = small_group_deviation(p, mech, pols, 1, best_response(batch, 1, p), EVAL_SEEDS)
    pooled = small_group_deviation(p, mech, pols, 1, best_response(batch, 1, p, pooled=True), EVAL_SEEDS)
    print(f"\n  unhealthy, small group gains: same rule {same['mean']:+.4f} +- {same['ci95']:.4f}, "
          f"own-offer best response {own['mean']:+.4f} +- {own['ci95']:.4f}, "
          f"pooled best response {pooled['mean']:+.4f} +- {pooled['ci95']:.4f}")
    print(f"  threshold and qlearning without explorers: identical values {np.allclose(pols[1].V, qpols[1].W)}")
    assert abs(same["mean"]) <= max(same["ci95"], 0.01)       # the test itself: no gain for no change
    assert abs(own["mean"]) <= max(own["ci95"], 0.01)         # own offers: blind
    assert pooled["mean"] - pooled["ci95"] > 0.05             # pooled: a large, significant gain
    # without exploration the greedy rule is the behaviour, so both learners compute the same values
    assert np.allclose(pols[0].V, qpols[0].W) and np.allclose(pols[1].V, qpols[1].W)


@pytest.mark.slow
def test_late_explorers_keep_the_list_uncongested_but_miss_the_safe_route(level1):
    """With explorers who follow the rule until the usual acceptance wait (5%, fading by 0.8 per
    round), the list stays uncongested in every evaluation world and the unhealthy become a little
    more selective at long waits, but they still do not learn the safe route: a small group
    waiting for a fresh safe kidney still gains about +0.15. Learning it would move the list to
    the fragile profile of experiments/profiles.py, worse for both types (a social dilemma)."""
    print()
    for policy in ["learned", "qlearning"]:
        p, mech, pols = level1[(policy, 0.05)]
        _, _, blind = level1[(policy, 0.0)]
        discards = [run["discard_risky"] for run in evaluate(p, mech, pols, list(range(10)))]
        batch = environment_batch(p, mech, pols, ENV_SEEDS)
        pooled = small_group_deviation(p, mech, pols, 1, best_response(batch, 1, p, pooled=True), EVAL_SEEDS)
        with_explorers, without = boundaries(pols[1], p, 1, (1.2,)), boundaries(blind[1], p, 1, (1.2,))
        print(f"  {policy:<9} risky discarded in 10 worlds {np.round(discards, 2)}; unhealthy d-boundary "
              f"at wait 1.2 {with_explorers[0]} (without explorers {without[0]}); small group on pooled "
              f"best response {pooled['mean']:+.4f} +- {pooled['ci95']:.4f}")
        assert max(discards) < 0.3                             # uncongested in every world
        assert with_explorers[0] < without[0]                  # a little more selective at long waits
        assert pooled["mean"] - pooled["ci95"] > 0.1           # the safe route is still not learned
        assert abs(pooled["mean"] - 0.15) < 0.03
