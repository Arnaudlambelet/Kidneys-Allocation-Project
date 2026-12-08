"""Value network (policies/value_network.py): starts, features, targets = QLearning's, fit, sharing."""
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.qlearning import QLearning
from kidneysim.policies.value_network import ValueNetwork, ValueModel
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.training import train, evaluate
from kidneysim.metrics import aggregate
from kidneysim.diagnostics import accept_intervals, probe_grid


def offers(n, risky, d, wait, j=1, nu=0.6):
    return {"risky": np.full(n, risky), "d": np.asarray(d), "wait": np.asarray(wait, float),
            "nu": np.full(n, nu), "patient_type": np.full(n, j)}


def test_starts_accept_everything_or_refuse_risky_exactly():
    p = load_config("configs/level1.yaml")
    rng = np.random.default_rng(0)
    accept, refuse = ValueNetwork(1, p, start="accept_all"), ValueNetwork(1, p, start="refuse_all")
    risky = offers(3, True, [0, 50, 200], [0.0, 1.0, 5.0])
    fresh_safe = offers(3, False, [0, 0, 0], [0.0, 1.0, 5.0])
    assert accept.decide(risky, rng).all() and accept.decide(fresh_safe, rng).all()
    assert not refuse.decide(risky, rng).any()
    assert refuse.decide(fresh_safe, rng).all()          # 1 * kappa(0) = 1 >= W = 1
    assert not refuse.decide(offers(1, False, [1], [0.0]), rng).any()   # a declined safe kidney: < 1


def test_features_describe_the_patient_and_the_wait_is_capped():
    p = load_config("configs/level1.yaml")
    pol = ValueNetwork(1, p)
    pol.wait_cap = 1.0
    X = pol.inputs(offers(3, True, [0, 0, 0], [0.5, 1.0, 3.0]))
    print(f"\nfeatures (wait, delta, nu):\n{X}")
    assert np.allclose(X, [[0.5, 0.5, 0.6], [1.0, 0.5, 0.6], [1.0, 0.5, 0.6]])
    assert "d" not in pol.features and "risky" not in pol.features     # W is an afterstate value


def test_targets_equal_qlearning_targets():
    """With the same W (a table on wait bins), the network's samples and targets are QLearning's."""
    p = rescale(load_config("configs/level1.yaml"), 100)
    p.horizon, p.warmup = 15.0, 5.0
    p.policy = "qlearning"
    mech, pols = make_mechanism(p), make_policies(p)
    pols[0].W[:] = np.linspace(0.7, 1.0, len(pols[0].W))
    pols[1].W[:] = np.linspace(0.2, 0.7, len(pols[1].W))
    batch = []
    for s in [0, 1]:
        inst = make_instance(p, s)
        batch.append((inst, simulate(p, inst, mech, pols, np.random.default_rng(s), record_offers=True)))
    for j in range(2):
        q = pols[j]
        net = ValueNetwork(j, p)
        net.W = lambda obs, q=q: q.W[q.wait_bin(obs["wait"])]
        b_q, t_q = q.samples(batch)
        b_n, obs, t_n = net.samples(batch)
        print(f"\ntype {j}: {len(b_q)} samples, mean target {t_q.mean():.4f} (qlearning) vs {t_n.mean():.4f}")
        assert len(b_q) > 1000
        assert np.array_equal(b_q, b_n) and np.allclose(t_q, t_n)
        assert np.allclose(obs["wait"], q.bins[b_q]) and (obs["patient_type"] == j).all()


def test_network_learns_a_known_value_of_waiting():
    """Noisy 0/1 targets with mean W(t) = 0.3 + 0.2 t: after a few damped fits W is within 0.03."""
    rng = np.random.default_rng(0)
    model = ValueModel(1, 0.0, seed=0)
    model.join()
    truth = lambda t: 0.3 + 0.2 * t
    for _ in range(8):
        wait = rng.uniform(0, 3, 50000)
        model.add(wait[:, None], (rng.random(len(wait)) < truth(wait)).astype(float))
    grid = np.linspace(0.1, 2.9, 15)
    error = np.abs(model.predict(grid[:, None]) - truth(grid))
    print(f"\nmax |W - truth| on [0.1, 2.9]: {error.max():.4f}")
    assert error.max() < 0.03


def test_shared_model_fits_once_every_type_has_its_samples():
    p = load_config("configs/level0.yaml")
    model = ValueModel(3, 0.0)
    a, b = ValueNetwork(0, p, model=model), ValueNetwork(1, p, model=model)
    assert model.members == 2
    X = np.array([[0.5, 0.15, 0.4], [0.5, 0.5, 0.6]])
    model.add(X[:1], np.array([0.8]))
    assert not model.fitted                    # waits for the second type
    model.add(X[1:], np.array([0.4]))
    assert model.fitted and model.pending == []
    assert a.model is b.model
    # a new make_policies call builds a new shared model
    p.policy = "value_network_shared"
    first, second = make_policies(p), make_policies(p)
    assert first[0].model is first[1].model and first[0].model is not second[0].model


@pytest.mark.slow
def test_level0_reaches_equilibrium_1_per_type_and_shared():
    """From 'accept everything', the per-type networks reach AJQ equilibrium 1 (healthy never accept
    a risky kidney, unhealthy always), and one network shared by both types reaches the same outcomes."""
    outcomes = {}
    for policy in ["value_network", "value_network_shared"]:
        p = load_config("configs/level0.yaml")
        p.policy = policy
        mech, pols = make_mechanism(p), make_policies(p)
        rounds = len(train(p, mech, pols, rounds=30, per_round=2))
        rules = [accept_intervals(pol, probe_grid(p, j)) for j, pol in enumerate(pols)]
        outcomes[policy] = aggregate(evaluate(p, mech, pols, [0, 1, 2]))["mean"]
        m = outcomes[policy]
        print(f"\n{policy}: {rounds} rounds, risky accepted: healthy {rules[0]}, unhealthy {rules[1]}; "
              f"T_safe {m['wait_safe']:.3f}, T_risky {m['wait_risky']:.3f}, welfare {m['welfare_healthy']:.3f} / "
              f"{m['welfare_unhealthy']:.3f}")
        assert rules == ["never", "always"]
    for k in ["wait_safe", "wait_risky", "discard_risky", "welfare_healthy", "welfare_unhealthy"]:
        assert abs(outcomes["value_network"][k] - outcomes["value_network_shared"][k]) < 1e-9
