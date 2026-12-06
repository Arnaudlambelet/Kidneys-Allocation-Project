"""Surrogate models: learn "inputs -> outcome" from the sweep, to predict instantly.

Plain numpy, in the spirit of the course labs:
  - polynomial features of the (standardized) inputs;
  - ridge regression for continuous outcomes (welfare, discards, waits);
  - L2-regularized logistic regression for yes/no outcomes (do patients accept risky kidneys?);
  - k-fold cross-validation to choose the degree and lambda;
  - a Pareto filter to list the settings that cannot be improved for one goal without
    hurting another.
"""
from itertools import combinations_with_replacement
import numpy as np


def poly_features(X, degree):
    """Columns: 1, x_i, x_i x_j, ... up to `degree` (all monomials)."""
    n, d = X.shape
    cols = [np.ones(n)]
    for k in range(1, degree + 1):
        for idx in combinations_with_replacement(range(d), k):
            cols.append(np.prod(X[:, idx], axis=1))
    return np.column_stack(cols)


class _Poly:
    """Shared part: standardize the inputs with the training data, then expand them."""

    def __init__(self, degree=2, lam=1e-3):
        self.degree, self.lam = degree, lam

    def _features(self, X, fit=False):
        X = np.asarray(X, float)
        if fit:
            self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-12
        return poly_features((X - self.mean) / self.std, self.degree)

    def _penalty(self, n_features):
        """lambda on every weight except the intercept (column 0)."""
        P = self.lam * np.eye(n_features)
        P[0, 0] = 0.0
        return P


class Ridge(_Poly):
    """Ridge regression on polynomial features: min ||y - Phi w||^2 / n + lam ||w||^2."""

    def fit(self, X, y):
        Phi = self._features(X, fit=True)
        n = len(y)
        A = Phi.T @ Phi / n + self._penalty(Phi.shape[1])
        self.w = np.linalg.solve(A, Phi.T @ np.asarray(y, float) / n)
        return self

    def predict(self, X):
        return self._features(X) @ self.w


class Logistic(_Poly):
    """L2-regularized logistic regression on polynomial features, fitted with Newton steps."""

    def fit(self, X, y, iters=50):
        Phi, y = self._features(X, fit=True), np.asarray(y, float)
        n, P = len(y), self._penalty(Phi.shape[1])
        self.w = np.zeros(Phi.shape[1])
        for _ in range(iters):
            p = sigmoid(Phi @ self.w)
            grad = Phi.T @ (p - y) / n + P @ self.w
            H = (Phi * (p * (1 - p))[:, None]).T @ Phi / n + P + 1e-9 * np.eye(len(self.w))
            step = np.linalg.solve(H, grad)
            self.w -= step
            if np.abs(step).max() < 1e-8:
                break
        return self

    def predict_proba(self, X):
        return sigmoid(self._features(X) @ self.w)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(float)


class KernelRidge:
    """Ridge regression with a Gaussian (RBF) kernel: a smooth but LOCAL fit, which can
    follow sharp changes (e.g. the switch to a congested list) that a global polynomial cannot.
    gamma = how local (larger = more local); lam = regularization."""

    def __init__(self, gamma=1.0, lam=1e-3):
        self.gamma, self.lam = gamma, lam

    def _kernel(self, A, B):
        sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-self.gamma * np.maximum(sq, 0))

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-12
        self.Z = (X - self.mean) / self.std
        self.y_mean = y.mean()
        K = self._kernel(self.Z, self.Z)
        self.alpha = np.linalg.solve(K + self.lam * len(y) * np.eye(len(y)), y - self.y_mean)
        return self

    def predict(self, X):
        Z = (np.asarray(X, float) - self.mean) / self.std
        return self._kernel(Z, self.Z) @ self.alpha + self.y_mean


class Constant:
    """Baseline: always predicts the training mean (or the majority class)."""

    def __init__(self, classify=False):
        self.classify = classify

    def fit(self, X, y):
        m = np.mean(y)
        self.value = float(m >= 0.5) if self.classify else m
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


class Transformed:
    """Any model above, fed transformed inputs (e.g. log k instead of k). A good input scale
    is where the theory says the effect is regular: the rounds a kidney needs fall like 1/k,
    so welfare is smooth in log k but bends sharply near k = 1."""

    FUNCTIONS = {"log": np.log, "sqrt": np.sqrt, "inverse": lambda v: 1.0 / v}

    def __init__(self, model, transforms):
        self.model, self.transforms = model, transforms     # {column index: function name}

    def _apply(self, X):
        X = np.array(X, float)
        for j, name in self.transforms.items():
            X[:, j] = self.FUNCTIONS[name](X[:, j])
        return X

    def fit(self, X, y):
        self.model.fit(self._apply(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self._apply(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self._apply(X))


def sigmoid(t):
    return 1 / (1 + np.exp(-np.clip(t, -30, 30)))


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - pred) ** 2)))


def error_rate(y, pred):
    return float(np.mean(np.asarray(y) != pred))


def r2(y, pred):
    y = np.asarray(y, float)
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def kfold_indices(n, k, rng):
    """k disjoint validation folds covering 0..n-1 once each (shuffled)."""
    return np.array_split(rng.permutation(n), k)


def cross_validate(make_model, X, y, folds, loss):
    """Mean training and validation loss over the folds."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    train_loss, val_loss = [], []
    for val in folds:
        tr = np.setdiff1d(np.arange(len(y)), val)
        model = make_model().fit(X[tr], y[tr])
        train_loss.append(loss(y[tr], model.predict(X[tr])))
        val_loss.append(loss(y[val], model.predict(X[val])))
    return float(np.mean(train_loss)), float(np.mean(val_loss))


def choose_by_cv(model_class, X, y, params, lambdas, folds, loss):
    """Try every (param, lambda), where param is the degree (polynomial models) or gamma
    (kernel ridge). Return the best pair and the full table (for plots)."""
    table = []
    for param in params:
        for lam in lambdas:
            tr, val = cross_validate(lambda: model_class(param, lam), X, y, folds, loss)
            table.append({"param": param, "lambda": lam, "train": tr, "val": val})
    best = min(table, key=lambda row: row["val"])
    return (best["param"], best["lambda"]), table


def pareto_front(Y):
    """Mask of the rows of Y (to MAXIMIZE in every column) that no other row dominates."""
    Y = np.asarray(Y, float)
    keep = np.ones(len(Y), bool)
    for i in range(len(Y)):
        if not keep[i]:
            continue
        # rows at least as good everywhere and strictly better somewhere
        dominates = np.all(Y >= Y[i], axis=1) & np.any(Y > Y[i], axis=1)
        if dominates.any():
            keep[i] = False
    return keep
