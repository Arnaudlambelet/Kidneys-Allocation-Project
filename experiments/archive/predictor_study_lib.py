"""Predicting patients' decisions from logged offers: P(accept | delta, nu, wait, d, risky).

Data: the offers log of worlds simulated with frozen rules (here FCFS, level 1, the learned
threshold rule of each type). Each row is one offer: who was asked (delta, nu of their type),
how long they had waited, how many rounds of declines the kidney had (d), and whether it was risky.

Decision noise is NOT in the engine: it is applied after the fact to the logged offers,
    accept  iff  u * kappa(d) + N(0, sigma^2) >= V(wait)
with V the patient's own (frozen) value of waiting. The offers themselves stay those of the
noise-free world: a noisy accept does not remove the later offers of that kidney, and a noisy
decline of the real acceptor does not create offers further down the list.

Models (scikit-learn): logistic regression on polynomial features and a small MLP. The data are
split BY WORLD (all offers of one world on the same side), because offers of the same world are
strongly dependent (same list, same kidneys); hyperparameters by 5-fold CV over the training
worlds, again grouped by world.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from .engine import simulate
from .setting import make_instance, kappa
from .output import make_tables
from .metrics import summarize

FEATURES = ["delta", "nu", "wait", "d", "risky"]
EPS = 1e-15          # probabilities are clipped to [EPS, 1 - EPS] in the log-loss


def offer_dataset(params, mechanism, policies, seeds, rows_per_cell, rng):
    """Simulate one world per seed with frozen policies and return a sample of its offers made
    after the warm-up as a DataFrame: the features, the world, value = u * kappa(d),
    wait_value = V(wait) of the patient's own rule, logged (the decision taken in the
    simulation) and weight.
    Sampling is stratified by (patient type, organ): at most rows_per_cell offers per cell and
    world, uniform within the cell. Under FCFS at level 1 about 99% of offers are risky kidneys
    declined by healthy patients; a uniform sample would hardly contain the offers where wait
    and d decide. Sampling on features does not bias P(accept | features); weight = offers in the
    cell / offers kept recovers the log's own distribution for the metrics.
    Also returns one row per world: the share of offers accepted in each (type, organ) cell of the
    whole log after the warm-up (accept_<type>_<organ>) and the world's outcomes (metrics.summarize).
    The policies need a value(wait) method."""
    for pol in policies:
        pol.set_mode("eval")
    mechanism.set_mode("eval")
    delta = np.array([t.delta for t in params.patient_types])
    parts, per_world = [], []
    for s in seeds:
        inst = make_instance(params, s)
        raw = simulate(params, inst, mechanism, policies, np.random.default_rng(s), record_offers=True)
        o = raw["offers"]
        late = o["time"] > params.warmup                          # the list starts empty
        world = {"world": s, **summarize(make_tables(raw, inst, params), params)}
        rows, weight = [], []
        for t in range(len(policies)):
            for organ in (False, True):
                cell = np.flatnonzero(late & (o["patient_type"] == t) & (o["risky"] == organ))
                name = f"accept_{params.patient_types[t].name}_{'risky' if organ else 'safe'}"
                world[name] = o["accepted"][cell].mean() if len(cell) else np.nan
                kept = rng.choice(cell, size=min(rows_per_cell, len(cell)), replace=False)
                rows.append(kept)
                weight.append(np.full(len(kept), len(cell) / max(len(kept), 1)))
        rows, weight = np.concatenate(rows), np.concatenate(weight)
        j, risky, wait, d = o["patient_type"][rows], o["risky"][rows], o["wait"][rows], o["d"][rows]
        wait_value = np.empty(len(rows))
        for t, pol in enumerate(policies):
            wait_value[j == t] = pol.value(wait[j == t])
        parts.append(pd.DataFrame({
            "world": s, "delta": delta[j], "nu": o["nu"][rows], "wait": wait, "d": d,
            "risky": risky.astype(float),
            "value": np.where(risky, o["nu"][rows], 1.0) * kappa(d, params.eta),
            "wait_value": wait_value, "logged": o["accepted"][rows], "weight": weight}))
        per_world.append(world)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(per_world)


def noisy_labels(data, sigma, rng):
    """Decisions with noise: accept iff value + N(0, sigma^2) >= wait_value (sigma = 0: the rule)."""
    return (data["value"].to_numpy() + sigma * rng.standard_normal(len(data))
            >= data["wait_value"].to_numpy()).astype(int)


def rule_probability(data, sigma):
    """The true P(accept) when the rule and the noise are known: Phi((value - V(wait)) / sigma).
    With sigma = 0 it is the noise-free rule itself (0 or 1). No model can do better."""
    gap = data["value"].to_numpy() - data["wait_value"].to_numpy()
    if sigma == 0:
        return (gap >= 0).astype(float)
    return norm.cdf(gap / sigma)


def split_by_world(worlds, test_worlds):
    """Bool mask: True for the rows of the test worlds. No world is on both sides."""
    return np.isin(np.asarray(worlds), test_worlds)


def world_folds(worlds, n_folds=5):
    """CV folds over the training rows, grouped by world: list of (train rows, validation rows)."""
    worlds = np.asarray(worlds)
    return list(GroupKFold(n_splits=n_folds).split(worlds, groups=worlds))


def scores(y, p, weight=None):
    """AUC and log-loss of predicted probabilities p for labels y (0/1), each row counted with
    its weight (None: equally). AUC is nan when only one label occurs."""
    auc = roc_auc_score(y, p, sample_weight=weight) if 0 < np.mean(y) < 1 else np.nan
    return {"auc": auc, "log_loss": log_loss(y, np.clip(p, EPS, 1 - EPS), sample_weight=weight, labels=[0, 1])}


def make_models(seed=0):
    """The two models and their hyperparameter grids. The logistic regression gets polynomial
    features (degree chosen by CV): the true boundary, u * exp(-eta d) = V(wait), is not linear."""
    logistic = make_pipeline(PolynomialFeatures(include_bias=False), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    mlp = make_pipeline(StandardScaler(),
                        MLPClassifier(early_stopping=True, max_iter=300, random_state=seed))
    return {
        "logistic": (logistic, {"polynomialfeatures__degree": [1, 2, 3],
                                "logisticregression__C": [0.01, 1.0, 100.0]}),
        "mlp": (mlp, {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)],
                      "mlpclassifier__alpha": [1e-4, 1e-2]}),
    }


def fit_model(model, grid, X, y, worlds, n_folds=5):
    """Choose hyperparameters by world-grouped CV (log-loss), refit on all training rows."""
    search = GridSearchCV(model, grid, scoring="neg_log_loss", cv=world_folds(worlds, n_folds), n_jobs=-1)
    search.fit(X, y)
    return search


def permutation_importance(predict, X, y, groups, rng, weight=None, repeats=3):
    """How much the test AUC drops and the log-loss rises when a feature (or a group of
    features, e.g. delta and nu together) is shuffled across rows. predict(X) -> P(accept).
    groups: {name: [columns]}. Returns a DataFrame, one row per group."""
    base = scores(y, predict(X), weight)
    rows = []
    for name, columns in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[columns] = X[columns].to_numpy()[order]      # same order: keeps them together
            s = scores(y, predict(shuffled), weight)
            drops.append((base["auc"] - s["auc"], s["log_loss"] - base["log_loss"]))
        rows.append({"feature": name, "auc_drop": np.mean([a for a, _ in drops]),
                     "log_loss_rise": np.mean([b for _, b in drops])})
    return pd.DataFrame(rows)
