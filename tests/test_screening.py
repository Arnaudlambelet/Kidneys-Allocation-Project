"""Screening mechanisms: skip who would decline, offer first to who would accept."""
import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate, KIDNEY_TRANSPLANTED
from kidneysim.mechanisms import make_mechanism
from kidneysim.mechanisms.screening import auc
from kidneysim.policies import make_policies
from kidneysim.training import train


def small(**changes):
    p = load_config("configs/level0_eq1.yaml")
    p.lambda_p, p.lambda_s, p.lambda_r, p.expiry_rounds = 200, 80, 80, 92
    p.horizon, p.warmup = 20.0, 5.0
    for k, v in changes.items():
        setattr(p, k, v)
    return p


def test_oracle_places_every_kidney_at_the_first_offer():
    """With the patients' rules known (eq. 1 rules), every transplanted kidney is accepted by
    the first patient asked: d = 0, no round lost."""
    p = small(mechanism="oracle")
    pols = make_policies(p)
    mech = make_mechanism(p, pols)
    mech.set_mode("eval")
    inst = make_instance(p, 0)
    raw = simulate(p, inst, mech, pols, np.random.default_rng(0), record_offers=False)
    k = raw["kidneys"]
    used = k["outcome"] == KIDNEY_TRANSPLANTED
    fcfs = simulate(small(), inst, make_mechanism(small()), make_policies(small()),
                    np.random.default_rng(0), record_offers=False)["kidneys"]
    print(f"\n    oracle: mean rounds before acceptance {k['rounds'][used].mean():.2f}"
          f" (FCFS: {fcfs['rounds'][fcfs['outcome'] == KIDNEY_TRANSPLANTED].mean():.2f})")
    assert np.all(k["rounds"][used] == 0)


def test_predictor_learns_who_accepts():
    """After one round, the classifier separates the unhealthy (accept risky kidneys) from the
    healthy (never) at equilibrium-1 rules, and rounds before acceptance fall."""
    p = small(mechanism="predictor")
    pols = make_policies(p)
    mech = make_mechanism(p, pols)
    train(p, mech, pols, rounds=2, per_round=1, patience=1, min_rounds=2)
    inst = make_instance(p, 7)
    raw = simulate(p, inst, mech, pols, np.random.default_rng(7), record_offers=False)
    k = raw["kidneys"]
    risky = (k["outcome"] == KIDNEY_TRANSPLANTED) & inst.k_risky
    fcfs = simulate(small(), inst, make_mechanism(small()), make_policies(small()),
                    np.random.default_rng(7), record_offers=False)["kidneys"]
    f_risky = (fcfs["outcome"] == KIDNEY_TRANSPLANTED) & inst.k_risky
    print(f"\n    rounds before a risky kidney is accepted: predictor {k['rounds'][risky].mean():.2f},"
          f" FCFS {fcfs['rounds'][f_risky].mean():.2f}; models {sorted(mech.models)}")
    assert k["rounds"][risky].mean() < 0.2 * fcfs["rounds"][f_risky].mean()


def test_auc():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert abs(auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-12


def test_decision_noise():
    """sd 0: the same answer every time. sd > 0: an offer worth exactly V(wait) is accepted
    about half the time, one far above it almost always."""
    from kidneysim.policies.threshold import LearnedThreshold
    p = load_config("configs/level0.yaml")
    pol = LearnedThreshold(1, p)
    pol.V[:] = 0.6
    obs = {"risky": np.ones(20000, bool), "nu": np.full(20000, 0.6), "d": np.zeros(20000, int),
           "wait": np.full(20000, 0.5)}
    rng = np.random.default_rng(0)
    assert pol.decide(obs, rng).all()                      # 0.6 >= 0.6, no noise
    p.decision_noise = 0.05
    noisy = LearnedThreshold(1, p)
    noisy.V[:] = 0.6
    share = noisy.decide(obs, rng).mean()
    obs["nu"] = np.full(20000, 0.8)                        # 4 sd above V
    print(f"\n    noise 0.05: accepted {share:.3f} of offers worth V, {noisy.decide(obs, rng).mean():.4f} of offers worth V + 0.2")
    assert abs(share - 0.5) < 0.02 and noisy.decide(obs, rng).mean() > 0.999


def test_batch_plus_screening_asks_groups():
    """Predictor with k = 5: a kidney accepted in round d was shown to (d, d+1] groups of 5."""
    p = small(mechanism="predictor", batch_size=5, screen_threshold=0.3)
    pols = make_policies(p)
    mech = make_mechanism(p, pols)
    train(p, mech, pols, rounds=2, per_round=1, patience=1, min_rounds=2)
    raw = simulate(p, make_instance(p, 3), mech, pols, np.random.default_rng(3), record_offers=False)
    k = raw["kidneys"]
    used = k["outcome"] == KIDNEY_TRANSPLANTED
    assert mech.batch_size == 5 and mech.threshold == 0.3
    assert np.all(k["n_offers"][used] > k["rounds"][used] * 5)
    assert np.all(k["n_offers"][used] <= (k["rounds"][used] + 1) * 5)
