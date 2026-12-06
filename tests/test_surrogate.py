"""Surrogate models, sweep helpers and metrics."""
import numpy as np
from kidneysim.config import load_config
from kidneysim.surrogate import (poly_features, Ridge, Logistic, Constant, kfold_indices,
                                 cross_validate, choose_by_cv, rmse, error_rate, pareto_front)
from kidneysim.sweep import latin_hypercube, apply_inputs, run_config


def test_poly_features_count_and_values():
    X = np.array([[2.0, 3.0]])
    Phi = poly_features(X, 2)
    # 1, x1, x2, x1^2, x1 x2, x2^2
    assert np.allclose(Phi, [[1, 2, 3, 4, 6, 9]])


def test_ridge_recovers_a_known_polynomial():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 2))
    y = 1 + 2 * X[:, 0] - 3 * X[:, 0] * X[:, 1] + 0.5 * X[:, 1] ** 2
    model = Ridge(degree=2, lam=1e-10).fit(X, y)
    X_new = rng.uniform(-1, 1, (50, 2))
    y_new = 1 + 2 * X_new[:, 0] - 3 * X_new[:, 0] * X_new[:, 1] + 0.5 * X_new[:, 1] ** 2
    print(f"\n    ridge on an exact degree-2 polynomial: test rmse {rmse(y_new, model.predict(X_new)):.2e}")
    assert rmse(y_new, model.predict(X_new)) < 1e-6
    # a degree-1 model cannot fit it: cross-validation must prefer degree 2
    folds = kfold_indices(len(y), 5, rng)
    (deg, _), _ = choose_by_cv(Ridge, X, y, [1, 2, 3], [1e-8], folds, rmse)
    assert deg == 2


def test_strong_ridge_shrinks_to_the_mean():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(100, 1)), rng.normal(size=100)
    pred = Ridge(degree=1, lam=1e8).fit(X, y).predict(X)
    assert np.allclose(pred, y.mean(), atol=1e-6)


def test_logistic_learns_a_boundary():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (300, 2))
    y = (X[:, 0] + X[:, 1] > 1).astype(float)
    model = Logistic(degree=1, lam=1e-4).fit(X, y)
    err = error_rate(y, model.predict(X))
    base = error_rate(y, Constant(classify=True).fit(X, y).predict(X))
    print(f"\n    logistic on a linear boundary: error {err:.3f} (majority class {base:.3f})")
    assert err < 0.05 and base > 0.3


def test_kfold_covers_every_index_once():
    folds = kfold_indices(23, 5, np.random.default_rng(0))
    assert sorted(np.concatenate(folds)) == list(range(23))
    tr, val = cross_validate(lambda: Constant(), np.zeros((23, 1)), np.arange(23.0), folds, rmse)
    assert tr > 0 and val > 0


def test_pareto_front():
    Y = np.array([[1, 1], [2, 0], [0, 2], [0.5, 0.5], [2, 0]])
    # (0.5, 0.5) is dominated by (1, 1); duplicates (2, 0) dominate neither each other
    assert list(pareto_front(Y)) == [True, True, True, False, True]


def test_latin_hypercube_one_point_per_slice():
    pts = latin_hypercube(10, {"eps": (0.0, 1.0), "r": (0.1, 0.8)}, np.random.default_rng(0))
    eps = np.array([p["eps"] for p in pts])
    r = np.array([p["r"] for p in pts])
    assert sorted(np.floor(eps * 10).astype(int)) == list(range(10))
    assert r.min() >= 0.1 and r.max() <= 0.8


def test_apply_inputs_converts_ajq_units():
    p = load_config("configs/level0.yaml")                   # 500 patients per year
    q = apply_inputs(p, {"eps": 0.46, "s": 0.3, "r": 0.5, "eta": 1.0})
    assert q.expiry_rounds == 230 and q.lambda_s == 150 and q.lambda_r == 250
    assert abs(q.eta - 1.0 / 500) < 1e-15                     # per unit mass -> per round
    assert p.expiry_rounds == 230 and p.lambda_s == 200       # the original is not modified


def test_run_config_small():
    """One tiny configuration end to end: outcomes are in range, decisions are 0/1."""
    sweep = {"base_config": "configs/level0.yaml", "scale": 200, "horizon": 30, "warmup": 15,
             "policy": "learned", "train_rounds": 3, "per_round": 1, "eval_seeds": 1}
    row = run_config(sweep, {"eps": 0.46, "s": 0.4, "r": 0.4})
    print(f"\n    eps 0.46, s = r = 0.4 at 200/year: welfare {row['welfare_all']:.3f}, "
          f"discard {100 * row['discard']:.1f}%, healthy accept risky {row['accepts_risky_healthy']:.0f}")
    assert 0 <= row["welfare_all"] <= 1 and 0 <= row["discard"] <= 1
    assert row["accepts_risky_healthy"] in (0.0, 1.0)


def test_discard_counts_expired_and_exhausted():
    """A kidney nobody took is discarded, whether it hit the eps limit or ran out of patients."""
    from types import SimpleNamespace
    from kidneysim import metrics
    from kidneysim.engine import KIDNEY_TRANSPLANTED, EXPIRED, EXHAUSTED
    p = load_config("configs/level0.yaml")
    inst = SimpleNamespace(k_arrival=np.full(4, p.warmup + 1), k_risky=np.ones(4, bool))
    raw = {"kidneys": {"outcome": np.array([KIDNEY_TRANSPLANTED, EXPIRED, EXHAUSTED, EXHAUSTED])}}
    assert metrics.discard_rate(inst, raw, p) == 0.75
    assert metrics.expired_rate(inst, raw, p) == 0.25


def test_transformed_inputs():
    """A model fed log k fits y = log k exactly with a straight line; on raw k it cannot."""
    from kidneysim.surrogate import Transformed
    k = np.arange(1, 21, dtype=float)[:, None]
    y = np.log(k[:, 0])
    on_log = Transformed(Ridge(degree=1, lam=1e-12), {0: "log"}).fit(k, y)
    on_raw = Ridge(degree=1, lam=1e-12).fit(k, y)
    assert rmse(y, on_log.predict(k)) < 1e-8 < rmse(y, on_raw.predict(k))
