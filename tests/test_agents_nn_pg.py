"""Neural Q-learning and policy gradient (CLAUDE.md section 5.9). Quick checks only: the full
validation (fixed world, full game) is in experiments/compare_agents.py (too slow for a test)."""
import numpy as np
import pytest
import torch
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.qlearning_nn import NeuralQLearning
from kidneysim.policies.policy_gradient import PolicyGradient, gaussian_basis
from kidneysim.offers import available_offers
from kidneysim.training import train
from kidneysim.nn import MLP


def small_world(policy):
    p = load_config("configs/level0.yaml")
    p.lambda_p, p.lambda_s, p.lambda_r, p.expiry_rounds = 200, 80, 80, 92
    p.horizon, p.warmup, p.policy = 20.0, 5.0, policy
    return p


def test_mlp_fits_a_sigmoid():
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, (5000, 1))
    y = 1 / (1 + np.exp(-2 * X[:, 0]))
    net = MLP(1, seed=0, lr=3e-3)
    net.fit(X, y, epochs=150, batch_size=256)
    grid = np.linspace(-3, 3, 200)[:, None]
    rmse = np.sqrt(np.mean((net.predict(grid) - 1 / (1 + np.exp(-2 * grid[:, 0]))) ** 2))
    print(f"\n    MLP fit of sigmoid(2x) on [-3, 3]: RMSE {rmse:.4f} (asked < 0.01)")
    assert rmse < 0.01


def test_mlp_is_reproducible_and_starts_constant():
    a, b = MLP(3, seed=5, init_output=0.2), MLP(3, seed=5, init_output=0.2)
    X = np.random.default_rng(1).normal(size=(100, 3))
    print(f"\n    output before training: {a.predict(X[:3]).round(3)} (asked 0.2)")
    assert np.allclose(a.predict(X), 0.2)
    y = np.random.default_rng(2).uniform(size=100)
    a.fit(X, y, epochs=5), b.fit(X, y, epochs=5)
    assert np.allclose(a.predict(X), b.predict(X))


def test_trace_targets_follow_the_trajectory():
    """One patient declines three risky kidneys (0.6) then gets a safe one (1.0); another
    declines one and exits. The rule (q = 0.7) would decline the risky ones too."""
    q = NeuralQLearning(1, load_config("configs/level0.yaml"))
    t = {"value": np.array([0.6, 0.6, 0.6, 1.0, 0.6]),
         "declined": np.array([True, True, True, False, True]),
         "same_next": np.array([True, True, True, False, False]),
         "exited": np.array([False, False, False, False, True]),
         "late": np.ones(5, bool), "patient": np.array([0, 0, 0, 0, 1]), "x": np.zeros((5, 3))}
    q_decide, q_value = np.full(5, 0.7), np.full(5, 0.65)
    trace = q.targets(t, q_decide, q_value)
    q.trace = False
    one_step = q.targets(t, q_decide, q_value)
    print(f"\n    trace targets {trace}, one-step targets {one_step}")
    assert np.allclose(trace[[0, 1, 2, 4]], [1.0, 1.0, 1.0, 0.0])
    assert np.allclose(one_step[[0, 1, 2, 4]], [0.65, 0.65, 1.0, 0.0])


def test_offers_have_positions():
    p = small_world("safe_only")                       # risky kidneys travel down the list
    inst = make_instance(p, 0)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(0))
    o = available_offers(raw, p)
    print(f"\n    positions of available offers: max {o['position'].max()}, share at the top {np.mean(o['position'] == 0):.2f}")
    assert len(o["position"]) == len(o["wait"]) and o["position"].min() == 0
    assert o["position"][o["risky"]].max() > 50 and np.all(o["position"][~o["risky"]] == 0)


def test_policy_gradient_bandit_per_offer():
    """Accept -> 0.6, decline -> 0.8: the per-offer gradient must learn to decline."""
    pg = PolicyGradient(0, load_config("configs/level0.yaml"), exploration="offer")
    rng = np.random.default_rng(0)
    w, v = np.full(4000, 0.5), np.full(4000, 0.6)
    before = pg.prob_accept(w[:1], v[:1])[0]
    for _ in range(30):
        a = rng.random(4000) < pg.prob_accept(w, v)
        G = np.where(a, 0.6, 0.8)
        pg.gradient_step(w, v, a, G - G.mean())
    after = pg.prob_accept(w[:1], v[:1])[0]
    print(f"\n    P(accept) {before:.3f} -> {after:.3f} (declining is better)")
    assert after < 0.1 < before


def test_policy_gradient_bandit_per_patient():
    """Same bandit, per-patient thresholds: theta must move so that patients decline."""
    pg = PolicyGradient(0, load_config("configs/level0.yaml"), start="refuse_all")
    with torch.no_grad():
        pg.theta[0] = 0.6                                   # on the decision boundary
    ids = np.arange(4000)
    phi = gaussian_basis(np.full(4000, 0.5), pg.centers, pg.width)
    for _ in range(30):
        eps = pg.patient_noise(ids)
        theta_i = torch.tensor(pg.theta.detach().numpy() + pg.sigma * eps)
        G = np.where(0.6 >= (phi * theta_i.numpy()).sum(axis=1), 0.6, 0.8)
        loss = -(torch.tensor(G - G.mean()) * -((theta_i - pg.theta) ** 2).sum(axis=1)
                 / (2 * pg.sigma ** 2)).mean()
        pg.opt.zero_grad(), loss.backward(), pg.opt.step()
        pg.round += 1
        pg.noise_table = None
    b = pg.b(np.array([0.5]))[0]
    print(f"\n    b(0.5) 0.600 -> {b:.3f} (above 0.6 = declines a kidney worth 0.6)")
    assert b > 0.7


def test_patient_noise_is_antithetic_and_fixed_within_a_round():
    pg = PolicyGradient(0, load_config("configs/level0.yaml"))
    e = pg.patient_noise(np.arange(10))
    assert np.allclose(e[0::2], -e[1::2]) and np.allclose(e, pg.patient_noise(np.arange(10)))
    pg.round, pg.noise_table = 1, None
    assert not np.allclose(e, pg.patient_noise(np.arange(10)))


@pytest.mark.parametrize("name", ["qlearning_nn", "qlearning_nn_selective", "policy_gradient",
                                  "policy_gradient_selective"])
def test_new_agents_train_and_decide(name):
    """Every new policy trains for 2 rounds in a small world and gives valid decisions."""
    p = small_world(name)
    p.horizon = 15.0
    pols = make_policies(p)
    mech = make_mechanism(p, pols)
    history = train(p, mech, pols, rounds=2, per_round=1, min_rounds=2)
    obs = {"patient_type": np.zeros(4, int), "nu": np.full(4, 0.4),
           "risky": np.array([False, True, False, True]), "d": np.zeros(4, int),
           "wait": np.array([0.1, 0.1, 2.0, 2.0]), "position": np.zeros(4, int)}
    a = pols[0].decide(obs, np.random.default_rng(0))
    print(f"\n    {name}: {len(history)} rounds, threshold {pols[0].threshold():.2f},"
          f" decisions (safe, risky) at waits 0.1 / 2.0: {a}")
    assert len(history) == 2 and a.dtype == bool and a.shape == (4,)
