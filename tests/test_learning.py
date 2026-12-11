"""LearnedThreshold and the rounds loop (step 6)."""
from types import SimpleNamespace
import numpy as np
from kidneysim.config import load_config, rescale
from kidneysim.engine import WAITING, TRANSPLANTED, EXITED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.fixed import safe_only
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.training import train


def hand_made_batch(p):
    """A fake round with known answers, for type 0 (healthy, nu = 0.4).
    20 patients transplanted after 0.52 years (utility 1), 20 left after 1.02 years (utility 0),
    plus patients the policy must ignore: censored, arrived in the warm-up, other type."""
    t0 = p.warmup + 1
    stay = [0.52] * 20 + [1.02] * 20 + [5.0, 0.3, 0.3]
    utility = [1.0] * 20 + [0.0] * 20 + [0.0, 1.0, 1.0]
    status = [TRANSPLANTED] * 20 + [EXITED] * 20 + [WAITING, TRANSPLANTED, TRANSPLANTED]
    arrival = [t0] * 41 + [p.warmup - 1, t0]
    p_type = [0] * 42 + [1]
    inst = SimpleNamespace(p_arrival=np.array(arrival), p_type=np.array(p_type))
    raw = {"patients": {"end": np.array(arrival) + np.array(stay), "utility": np.array(utility),
                        "status": np.array(status)}}
    return [(inst, raw)]


def test_value_of_waiting_on_hand_made_batch():
    p = load_config("configs/level0.yaml")
    pol = LearnedThreshold(0, p, start="refuse_all", step=1.0)   # step 1: V = the new estimate
    pol.update(hand_made_batch(p))
    t = pol.bins
    # before 0.52 everyone is still there: half get 1, half get 0
    assert np.allclose(pol.V[t < 0.5], 0.5)
    # between 0.52 and 1.02 only those who will leave remain; after that, flat extrapolation
    assert np.allclose(pol.V[t > 0.55], 0.0)
    # decisions: risky refused while V = 0.5 > nu = 0.4, accepted once V = 0; safe always accepted
    obs = {"risky": np.array([True, True, False]), "nu": np.full(3, 0.4),
           "wait": np.array([0.2, 0.7, 0.2]), "d": np.zeros(3, int)}   # d: declines so far (engine field)
    assert list(pol.decide(obs, np.random.default_rng(0))) == [False, True, True]


def test_too_little_data_keeps_old_values():
    p = load_config("configs/level0.yaml")
    pol = LearnedThreshold(0, p, start="refuse_all")
    inst, raw = hand_made_batch(p)[0]
    few = slice(0, 5)                                    # 5 patients: no bin has 20
    small = (SimpleNamespace(p_arrival=inst.p_arrival[few], p_type=inst.p_type[few]),
             {"patients": {f: v[few] for f, v in raw["patients"].items()}})
    pol.update([small])
    assert np.all(pol.V == 1.0)


def test_changed_reports_new_decisions_only():
    p = load_config("configs/level0.yaml")
    assert not safe_only(0, p).changed({})
    pol = LearnedThreshold(0, p, start="refuse_all", step=1.0)
    old = pol.state()
    pol.update(hand_made_batch(p))                       # threshold stays 0 ("never")
    assert not pol.changed(old)
    pol.V[:] = 0.0                                       # now accepts every risky kidney
    assert pol.changed(old)


def small_level0(policy):
    """Level 0 at 200 patients/year: fast, and still reaches AJQ equilibrium 1."""
    p = rescale(load_config("configs/level0.yaml"), 200)   # s = r = 0.4, eps = 0.46 -> 92 rounds
    p.horizon, p.warmup = 30, 15
    p.policy = policy
    return p


def test_train_with_fixed_and_learned_types():
    # used to crash: a fixed policy has no threshold to compare
    p = small_level0("learned")
    p.patient_types[0].policy = "safe_only"
    policies = make_policies(p)
    history = train(p, make_mechanism(p), policies, rounds=3, per_round=1, patience=1, min_rounds=1)
    assert 1 <= len(history) <= 3
    assert policies[0].state() == {"accept_risky": False}


def test_learning_reaches_ajq_equilibrium_1_from_both_starts():
    print()
    for start in ["learned", "learned_selective"]:
        p = small_level0(start)
        policies = make_policies(p)
        history = train(p, make_mechanism(p), policies, rounds=10, per_round=1,
                        patience=2, min_rounds=3)
        healthy, unhealthy = policies[0].threshold(), policies[1].threshold()
        print(f"    start {start:<18} rounds {len(history):>2}   accept risky if wait < X: "
              f"healthy X = {healthy:.2f}, unhealthy X = {unhealthy:.2f}   (eq. 1: 0 and > T_risky = 0.45)")
        assert healthy == 0                       # healthy never accept a risky kidney
        # unhealthy accept at every wait they actually reach (risky kidneys come at about 0.45)
        assert unhealthy > 0.8


def test_decision_noise():
    """Decision noise: accept iff value + N(0, sigma^2) >= value of waiting. sigma = 0 is the rule itself and
    draws nothing (a world is unchanged); with sigma > 0 the share accepted is Phi((value - V) / sigma), the
    best response decides with the same noise, and the checks (agreement) compare the noise-free rules."""
    from scipy.stats import norm
    from kidneysim.setting import make_instance
    from kidneysim.engine import simulate
    from kidneysim.diagnostics import agreement, probe_grid
    from kidneysim.policies.bellman import BellmanPolicy
    p = rescale(load_config("configs/level1.yaml"), 200)
    p.horizon, p.warmup = 20.0, 10.0
    n = 200000
    obs = {"patient_type": np.zeros(n, int), "nu": np.full(n, 0.6), "risky": np.ones(n, bool),
           "d": np.zeros(n, int), "wait": np.full(n, 0.3), "position": np.zeros(n, int)}
    for sigma in (0.0, 0.05, 0.1):
        p.decision_noise = sigma
        pol = LearnedThreshold(1, p)
        pol.V[:] = 0.55
        pol.set_mode("eval")
        share = pol.decide(obs, np.random.default_rng(0)).mean()
        expected = 1.0 if sigma == 0 else norm.cdf((0.6 - 0.55) / sigma)
        print(f"  sigma {sigma:<5g} share accepting a risky kidney worth 0.6 against V = 0.55: {share:.4f}  "
              f"(Phi((0.6 - 0.55) / sigma) = {expected:.4f})")
        assert abs(share - expected) < 0.005
        rule = BellmanPolicy(pol.V, pol.bin_width, p.eta, decision_noise=sigma)
        assert abs(rule.decide(obs, np.random.default_rng(1)).mean() - expected) < 0.005
        assert agreement(pol, BellmanPolicy(pol.V, pol.bin_width, p.eta), probe_grid(p, 1))["uniform"] == 1.0

    # sigma = 0 leaves a world exactly as without the option; sigma > 0 changes the decisions
    inst = make_instance(p, 0)
    outcomes = []
    for sigma in (None, 0.0, 0.1):
        q = rescale(load_config("configs/level1.yaml"), 200)
        q.horizon, q.warmup, q.policy = 20.0, 10.0, "learned_selective"
        if sigma is not None:
            q.decision_noise = sigma
        pols = make_policies(q)
        for pol in pols:
            pol.V[:] = 0.58          # the unhealthy (nu 0.6) take risky kidneys, the healthy (nu 0.4) do not
            pol.set_mode("eval")
        raw = simulate(q, inst, make_mechanism(q), pols, np.random.default_rng(0), record_offers=False)
        outcomes.append(raw["kidneys"]["recipient"])
    print(f"  risky kidneys transplanted with V = 0.58: sigma 0 "
          f"{np.sum((outcomes[1] >= 0) & inst.k_risky)}, sigma 0.1 {np.sum((outcomes[2] >= 0) & inst.k_risky)}")
    assert np.array_equal(outcomes[0], outcomes[1])
    assert not np.array_equal(outcomes[1], outcomes[2])
