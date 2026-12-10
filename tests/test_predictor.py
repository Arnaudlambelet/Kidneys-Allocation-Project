"""Predictor study: split by world, CV folds, metrics, noisy labels, offers dataset."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.predictor import (offer_dataset, noisy_labels, rule_probability, split_by_world,
                                 world_folds, scores, permutation_importance)


def test_split_by_world_keeps_each_world_on_one_side():
    worlds = np.repeat(np.arange(10), 50)
    test = split_by_world(worlds, [8, 9])
    assert set(worlds[test]) == {8, 9}
    assert set(worlds[~test]) == set(range(8))
    assert test.sum() == 100 and (~test).sum() == 400


def test_cv_folds_never_split_a_world():
    worlds = np.repeat(np.arange(8), 30)
    folds = world_folds(worlds, n_folds=5)
    assert len(folds) == 5
    seen = []
    for fit_rows, validation_rows in folds:
        assert not set(worlds[fit_rows]) & set(worlds[validation_rows])
        seen.extend(set(worlds[validation_rows]))
    assert sorted(seen) == list(range(8))           # each world validates exactly once
    print(f"\nvalidation worlds per fold: {[sorted(int(w) for w in set(worlds[v])) for _, v in folds]}")


def test_scores_known_values():
    rng = np.random.default_rng(0)
    y = (rng.random(10000) < 0.2).astype(int)
    rate = y.mean()
    majority = scores(y, np.full(len(y), rate))
    entropy = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))
    print(f"\nmajority: AUC {majority['auc']:.4f} (theory 0.5), log-loss {majority['log_loss']:.5f} "
          f"(entropy {entropy:.5f})")
    assert majority["auc"] == 0.5
    assert abs(majority["log_loss"] - entropy) < 1e-9
    perfect = scores(y, y.astype(float))
    assert perfect["auc"] == 1.0 and perfect["log_loss"] < 1e-12
    assert abs(scores(y, np.full(len(y), 0.5))["log_loss"] - np.log(2)) < 1e-12
    # a confident mistake costs -ln(1e-15) = 34.5 (clipping)
    assert abs(scores(np.array([0, 1]), np.array([0.0, 0.0]))["log_loss"] - 34.539 / 2) < 1e-3


def test_noisy_labels_follow_the_probit():
    gap = np.repeat([-0.1, -0.05, 0.0, 0.05, 0.1], 20000)
    data = pd.DataFrame({"value": 0.5 + gap, "wait_value": np.full(len(gap), 0.5)})
    assert np.array_equal(noisy_labels(data, 0.0, np.random.default_rng(0)), (gap >= 0).astype(int))
    y = noisy_labels(data, 0.05, np.random.default_rng(1))
    print()
    for g in np.unique(gap):
        share, theory = y[gap == g].mean(), norm.cdf(g / 0.05)
        print(f"gap {g:+.2f}: accept share {share:.4f}, Phi(gap / sigma) = {theory:.4f}")
        assert abs(share - theory) < 0.01
    assert np.allclose(rule_probability(data, 0.05), norm.cdf(gap / 0.05))


def test_permutation_importance_finds_the_only_feature_used():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.random(5000), "b": rng.random(5000)})
    y = (X["a"] > 0.5).astype(int).to_numpy()
    predict = lambda Z: np.clip(Z["a"].to_numpy(), 0.01, 0.99)
    imp = permutation_importance(predict, X, y, {"a": ["a"], "b": ["b"]}, rng)
    print(f"\n{imp}")
    assert imp["auc_drop"][0] > 0.3 and imp["auc_drop"][1] == 0


def test_offer_dataset_reproduces_the_logged_decisions():
    """With sigma = 0 the relabelled decisions are exactly the ones the engine took."""
    p = rescale(load_config("configs/level1.yaml"), 100)
    p.horizon, p.warmup = 12.0, 4.0
    mech, pols = make_mechanism(p), make_policies(p)
    pols[0].V[:] = np.linspace(0.5, 1.0, len(pols[0].V))     # healthy: more selective with time
    pols[1].V[:] = 0.4                                        # unhealthy: accept risky while fresh
    data, per_world = offer_dataset(p, mech, pols, [0, 1], 300, np.random.default_rng(0))
    cells = data.groupby(["world", "delta", "risky"]).agg(rows=("weight", "size"), offers=("weight", "sum"))
    print(f"\n{len(data)} rows, accept rate {data['logged'].mean():.4f}\n{cells}")
    print(per_world[["world", "discard_risky", "accept_unhealthy_risky", "accept_healthy_risky"]])
    assert set(data["world"]) == {0, 1}
    assert (cells["rows"] <= 300).all()                   # the cap is per world and (type, organ) cell
    # the weights add up to the offers made after the warm-up in each world, and the per-world
    # acceptance rate is that of the whole log, not of the sample
    for i, s in enumerate([0, 1]):
        o = simulate(p, make_instance(p, s), mech, pols, np.random.default_rng(s))["offers"]
        late = o["time"] > p.warmup
        assert abs(data["weight"][data["world"] == s].sum() - late.sum()) < 1e-6
        cell = late & (o["patient_type"] == 1) & o["risky"]
        assert per_world["accept_unhealthy_risky"][i] == o["accepted"][cell].mean()
    assert (data["delta"].isin([0.15, 0.5])).all() and data["logged"].any()
    assert np.array_equal(noisy_labels(data, 0.0, np.random.default_rng(0)), data["logged"].astype(int))
