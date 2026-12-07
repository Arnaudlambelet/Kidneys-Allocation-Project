"""Bandit agents (step 10b): arms, replay, updates, then learning at level 0 (slow)."""
from types import SimpleNamespace
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.engine import WAITING, TRANSPLANTED, EXITED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bandit import ThresholdBandit
from kidneysim.policies.bellman import best_response, offer_data
from kidneysim.training import train, evaluate
from kidneysim.metrics import aggregate
from kidneysim.diagnostics import (environment_batch, small_group_deviation, model_gain, probe_grid,
                                   path_weights, agreement)

EVAL_SEEDS = [0, 1, 2, 3, 4]
ENV_SEEDS = [2000, 2001, 2002, 2003]


def test_arms_follow_the_probabilities():
    p = load_config("configs/level0.yaml")
    p.bandit_algorithm, p.bandit_exploration = "exp3", 0.09
    bandit = ThresholdBandit(1, p)                       # 90% of the weight on "always"
    patients = np.arange(50000)
    shares = np.bincount(bandit.arm_of(patients), minlength=len(bandit.arms)) / len(patients)
    print(f"\n  played shares {np.round(shares, 3)}\n  expected      {np.round(bandit.played(), 3)}")
    assert np.allclose(shares, bandit.played(), atol=0.005)       # never share and exp3's included
    assert (bandit.arm_of(patients) == bandit.arm_of(patients)).all()   # a patient keeps her arm
    obs = {"patient": patients[:4], "risky": np.ones(4, bool), "wait": np.array([0.1, 0.4, 2.0, 9.0]),
           "d": np.zeros(4, int), "nu": np.full(4, 0.6)}
    bandit.set_mode("eval")
    assert bandit.decide(obs, np.random.default_rng(0)).all()      # eval: the best arm, "always"
    bandit.log_weights[:] = 0
    bandit.log_weights[2] = 5                                      # best arm: wait < 0.5
    assert list(bandit.decide(obs, np.random.default_rng(0))) == [True, True, False, False]


def test_replay_on_hand_made_trajectories():
    p = load_config("configs/level0.yaml")              # warm-up 25, horizon 50: settled = arrived in (25, 40)
    bandit = ThresholdBandit(0, p)                       # healthy, nu = 0.4
    bandit.arm_of = lambda patients: np.array([{0: 0, 1: 8, 2: 2}.get(i, 0) for i in patients])
    t0 = 26.0
    # patient 0 plays "never": risky at 0.1 and 0.6 declined, safe at 1.2 accepted
    # patient 1 plays "always": accepts a risky kidney at 0.1
    # patient 2 plays 0.5: declines a risky kidney at 0.6, leaves at 0.8
    # ignored: 3 censored, 4 arrived in the warm-up, 5 other type
    inst = SimpleNamespace(p_type=np.array([0, 0, 0, 0, 0, 1]),
                           p_arrival=np.array([t0, t0, t0, t0, 20.0, t0]))
    raw = {"patients": {"end": t0 + np.array([1.2, 0.1, 0.8, 24.0, 6.1, 0.1]),
                        "status": np.array([TRANSPLANTED, TRANSPLANTED, EXITED, WAITING, TRANSPLANTED, EXITED]),
                        "utility": np.array([1.0, 0.4, 0.0, 0.0, 1.0, 0.0])},
           "offers": {"patient": np.array([0, 1, 0, 2, 0]), "wait": np.array([0.1, 0.1, 0.6, 0.6, 1.2]),
                      "risky": np.array([True, True, True, True, False]), "d": np.zeros(5, int)}}
    utility, arm, explorer, own = bandit.replay([(inst, raw)])
    nan = np.nan
    expected = np.array([[1.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4],     # "never" replays every arm
                         [nan, nan, nan, nan, nan, nan, nan, nan, 0.4],     # "always" only itself
                         [nan, nan, 0.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]])    # 0.5: arms >= 0.5
    print(f"\n  replayed utilities (rows: patients 0-2, columns: arms {bandit.arms.tolist()})\n{utility}")
    assert np.allclose(utility, expected, equal_nan=True)
    assert list(own) == [1.0, 0.4, 0.0]


def test_with_deterioration_a_replayed_offer_is_worth_u_kappa_d():
    p = load_config("configs/level1.yaml")              # eta = 0.002 per round
    bandit = ThresholdBandit(1, p)                       # unhealthy, nu = 0.6
    bandit.arm_of = lambda patients: np.zeros(len(patients), int)    # everybody plays "never"
    t0 = 26.0
    inst = SimpleNamespace(p_type=np.array([1]), p_arrival=np.array([t0]))
    raw = {"patients": {"end": np.array([t0 + 1.0]), "status": np.array([TRANSPLANTED]),
                        "utility": np.array([1.0])},
           "offers": {"patient": np.array([0, 0]), "wait": np.array([0.3, 1.0]),
                      "risky": np.array([True, False]), "d": np.array([100, 0])}}
    utility = bandit.replay([(inst, raw)])[0][0]
    # "never" waits for the fresh safe kidney (1); arms from 0.5 take the risky one, declined 100 times
    assert utility[0] == 1.0 and utility[1] == 1.0
    assert np.allclose(utility[2:], 0.6 * np.exp(-0.002 * 100))


def test_an_arm_without_estimate_is_not_pushed_down():
    p = load_config("configs/level0.yaml")
    bandit = ThresholdBandit(0, p)
    bandit.log_weights[:] = 0
    gains = np.full(len(bandit.arms), np.nan)
    gains[[0, 1]] = [0.7, 0.5]                           # only two arms evaluated
    before = bandit.log_weights.copy()
    bandit.apply_gains(gains)
    moved = bandit.log_weights - before
    print(f"\n  log-weight changes {np.round(moved, 3)}")
    assert moved[0] > 0 > moved[1]                       # better than the average up, worse down
    assert (moved[2:] == 0).all()                        # no estimate: no change


# ---------------------------------------------------------------- learning at level 0 (slow)

@pytest.fixture(scope="module")
def level0():
    """Hedge from both starts and EXP3 from "accept everything", level 0, 500 patients/year.
    From "refuse" the bandit runs 40 rounds without early stopping (nothing moves, so the
    stopping rule would halt it after 8 rounds)."""
    out = {}
    for start, algorithm in [("bandit", "hedge"), ("bandit_selective", "hedge"), ("bandit", "exp3")]:
        p = rescale(load_config("configs/level0.yaml"), 500)
        p.policy, p.bandit_algorithm, p.explorers = start, algorithm, 0.05
        mech, pols = make_mechanism(p), make_policies(p)
        if start == "bandit_selective":
            train(p, mech, pols, rounds=40, per_round=2, patience=41, min_rounds=40)
        else:
            train(p, mech, pols, rounds=30, per_round=2)
        out[(start, algorithm)] = (p, mech, pols)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ["hedge", "exp3"])
def test_bandit_reaches_equilibrium_1_from_accept_everything(level0, algorithm):
    p, mech, pols = level0[("bandit", algorithm)]
    m = aggregate(evaluate(p, mech, pols, EVAL_SEEDS))["mean"]
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    print(f"\n  {algorithm}: T_safe {m['wait_safe']:.3f}, T_risky {m['wait_risky']:.3f}, welfare "
          f"{m['welfare_healthy']:.3f} / {m['welfare_unhealthy']:.3f} (fixed eq. 1 rules at 500/yr: "
          f"1.530, 0.589, 0.801 / 0.450)")
    gains = model_gain(p, mech, pols, EVAL_SEEDS)
    for j, name in enumerate(["healthy", "unhealthy"]):
        bandit = pols[j]
        group = small_group_deviation(p, mech, pols, j, best_response(batch, j, p, pooled=True), EVAL_SEEDS)
        grid = probe_grid(p, j)
        weights, _ = path_weights(offer_data(batch, j, p), grid)
        agree = agreement(bandit, best_response(batch, j, p), grid, weights)
        one = gains.loc[f"value_{name}"]
        print(f"  {name:<10} best arm {bandit.arms[bandit.best_arm()]}, time-averaged strategy "
              f"{np.round(bandit.average_strategy(), 2)}; regret {bandit.regret()[-1]:.3f} "
              f"(last 3 rounds +{bandit.regret()[-1] - bandit.regret()[-4]:.3f}); one patient "
              f"{one['mean']:+.4f}, small group {group['mean']:+.4f} +- {group['ci95']:.4f}, "
              f"on-path agreement {agree['on_path']:.3f}")
        assert abs(group["mean"]) <= max(group["ci95"], 0.02)
        assert abs(one["mean"]) < 0.01
        assert agree["on_path"] >= 0.95
        assert bandit.regret()[-1] - bandit.regret()[-4] < 0.03      # regret has stopped growing
    assert pols[0].arms[pols[0].best_arm()] <= 1.0                  # healthy: selective (ties up to 1)
    assert pols[1].arms[pols[1].best_arm()] >= 0.5                  # unhealthy: accept (theory 0.47)


@pytest.mark.slow
def test_from_refuse_everything_the_bandit_stays_in_equilibrium_2(level0):
    """Finding: from "refuse every risky kidney" the bandit stays in the congested equilibrium 2,
    because no threshold rule does better for a single patient: replayed on the same trajectories
    as "never", every arm ties with it within 0.001 (40 rounds). Risky kidneys only reach the top
    of the list, where waiting for the coming safe kidney is worth as much. Equilibrium 2 is an
    equilibrium against one patient deviating (a coordination trap); the type-level learners
    escape it because a whole type moves at once."""
    p, mech, pols = level0[("bandit_selective", "hedge")]
    m = aggregate(evaluate(p, mech, pols, EVAL_SEEDS))["mean"]
    unhealthy = pols[1]
    diffs = np.array(unhealthy.history["versus_never"])            # rounds x arms
    mean = diffs.mean(axis=0)
    half = 1.96 * diffs.std(axis=0, ddof=1) / np.sqrt(len(diffs))
    print(f"\n  hedge from refuse, {len(diffs)} rounds: most likely arms "
          f"{pols[0].arms[pols[0].best_arm()]:g} / {unhealthy.arms[unhealthy.best_arm()]:g}, risky "
          f"discarded {100 * m['discard_risky']:.1f}%, welfare {m['welfare_healthy']:.3f} / "
          f"{m['welfare_unhealthy']:.3f}")
    print("  unhealthy, arm minus never on paired replay (mean +- 95% CI over rounds): " +
          ", ".join(f"{x:g}: {d:+.4f} +- {e:.4f}" for x, d, e in zip(unhealthy.arms, mean, half)))
    assert unhealthy.best_arm() == 0 and pols[0].best_arm() == 0   # both types keep refusing
    assert m["discard_risky"] == 1.0                               # congested
    assert np.all(np.abs(mean) <= 0.001)                           # every arm ties with "never"
    assert np.all(mean + half < 0.002)                             # none is better, even at the CI bound
