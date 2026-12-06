"""LearnedThreshold and the rounds loop (step 6)."""
from types import SimpleNamespace
import numpy as np
from kidneysim.config import load_config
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
    p = load_config("configs/level0.yaml")
    p.horizon, p.warmup = 30, 15
    p.lambda_p, p.lambda_s, p.lambda_r, p.expiry_rounds = 200, 80, 80, 92   # s = r = 0.4, eps = 0.46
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
