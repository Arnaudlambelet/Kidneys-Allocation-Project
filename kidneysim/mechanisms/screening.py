"""Screening: skip the patients who would decline, offer the kidney first to those who
would accept (the idea discussed with Arnaud, 6 Dec 2026).

What deteriorates a kidney is the time spent offering it to patients who decline: each
round of offers is one more unit of d, and kappa(d) falls. If the mechanism knows who
would decline, it skips them at no cost, and the kidney reaches the first acceptor fresh.

Order: the patients PREDICTED to accept (in FCFS order: longest wait first), then all
the others (FCFS order). The engine counts d = position // k, so:
  - a right prediction: the first predicted acceptor accepts at d = 0, the kidney is fresh;
  - a wrong one: they decline, one round is lost (d = 1), the next one is asked, and so on;
  - if every predicted acceptor declines, the others are asked, as under FCFS.
Priority is kept among the patients who accept. Patients still decide freely and keep
learning (Q-learning): if a fresh kidney is worth taking, they learn to accept more.

With params.batch_size = k > 1 the predicted acceptors are asked k at a time (batch +
screening), and with screen_threshold < 0.5 the patients "at the limit" count as predicted
acceptors: a long-waiting patient with a 30% chance of accepting is asked in the first groups.

Two ways to know who would accept:
  - Oracle (version A, an upper bound): asks each patient's own rule in advance, for a fresh
    kidney. Unrealistic: no system knows every patient's rule; it says how far screening can go.
  - Predictor (version B, the realistic one): a classifier, retrained after each round on the
    offers made (who accepted what), predicts P(accept | patient type, wait, kidney type,
    declines so far) and evaluates it for a fresh kidney. It sees the medical type (urgency),
    never nu (private) nor the exit time (unknowable). In train mode, 5% of the kidneys are
    offered plain FCFS (exploration), so patients predicted to decline are still observed:
    otherwise a change in their behavior would never be seen.
"""
import numpy as np
from .fcfs import FCFS
from ..surrogate import Logistic, Constant


class Screening(FCFS):
    type_blind = False            # the order depends on the patients' predicted decisions

    def __init__(self, params, explore=0.05, seed=12345):
        super().__init__(params)
        # batch + screening: the predicted acceptors are asked k at a time (params.batch_size)
        self.batch_size = int(getattr(params, "batch_size", 1))
        self.explore = explore
        self.rng = np.random.default_rng(seed)    # its own stream: does not shift the engine's

    def predict(self, kidney, waiting, instance, time):
        """Bool array over `waiting`: would this patient accept this kidney, fresh?"""
        raise NotImplementedError

    def order(self, kidney, waiting, instance, time):
        if len(waiting) == 0 or (self.mode == "train" and self.rng.random() < self.explore):
            return waiting                         # plain FCFS (exploration)
        yes = self.predict(kidney, waiting, instance, time)
        return np.concatenate([waiting[yes], waiting[~yes]])


class Oracle(Screening):
    """Version A: the mechanism asks every patient's rule in advance (upper bound)."""
    wants_policies = True

    def predict(self, kidney, waiting, instance, time):
        n = len(waiting)
        obs = {"patient_type": instance.p_type[waiting], "nu": instance.p_nu[waiting],
               "risky": np.full(n, instance.k_risky[kidney]), "d": np.zeros(n, int),
               "wait": time - instance.p_arrival[waiting], "position": np.zeros(n, int),
               "patient": waiting}
        yes = np.zeros(n, bool)
        for j, pol in enumerate(self.policies):
            rows = obs["patient_type"] == j
            if rows.any():
                mode = getattr(pol, "mode", "eval")
                pol.mode = "eval"                  # the rule itself, without exploration
                yes[rows] = pol.decide({f: v[rows] for f, v in obs.items()}, self.rng)
                pol.mode = mode
        return yes


class Predictor(Screening):
    """Version B: a logistic regression per (patient type, kidney type), on the wait and the
    declines so far (polynomial features, degree 2), retrained after every round."""
    needs_offers = True

    def __init__(self, params, explore=0.05, seed=12345, degree=2, lam=1e-4, max_rows=200000):
        super().__init__(params, explore, seed)
        # offered first if P(accept) >= threshold: below 0.5, patients "at the limit" (often at
        # the top of the list) are asked in the first groups too
        self.threshold = float(getattr(params, "screen_threshold", 0.5))
        self.degree, self.lam, self.max_rows = degree, lam, max_rows
        self.models = {}                           # (type, risky) -> classifier
        self.quality = {}                          # (type, risky) -> held-out scores

    def predict(self, kidney, waiting, instance, time):
        if not self.models:
            return np.ones(len(waiting), bool)     # nothing learned yet: plain FCFS
        risky = bool(instance.k_risky[kidney])
        wait = time - instance.p_arrival[waiting]
        types = instance.p_type[waiting]
        yes = np.ones(len(waiting), bool)
        for j in np.unique(types):
            model = self.models.get((int(j), risky))
            if model is not None:
                rows = types == j
                X = np.column_stack([wait[rows], np.zeros(rows.sum())])     # fresh: d = 0
                if hasattr(model, "predict_proba"):
                    yes[rows] = model.predict_proba(X) >= self.threshold
                else:
                    yes[rows] = model.predict(X) >= 0.5
        return yes

    def update(self, batch):
        from ..offers import available_offers
        parts = [available_offers(raw, self.params) for _, raw in batch]
        o = {f: np.concatenate([q[f] for q in parts]) for f in parts[0]}
        d_mass = o["d"] / self.params.lambda_p     # declines so far, in paper units
        for j in np.unique(o["patient_type"]):
            for risky in (False, True):
                rows = np.flatnonzero((o["patient_type"] == j) & (o["risky"] == risky))
                if len(rows) < 50:
                    continue
                if len(rows) > self.max_rows:
                    rows = self.rng.choice(rows, self.max_rows, replace=False)
                X = np.column_stack([o["wait"][rows], d_mass[rows]])
                y = o["accepted"][rows].astype(float)
                self.models[(int(j), risky)], self.quality[(int(j), risky)] = fit_scored(
                    X, y, self.degree, self.lam, self.rng)

    def state(self):
        return {"quality": dict(self.quality)}


def fit_scored(X, y, degree, lam, rng, test_share=0.2):
    """Fit on 80%, score on the held-out 20% (accuracy, AUC, majority baseline), then refit
    on everything. A single class -> a constant predictor."""
    if y.min() == y.max():
        return Constant(classify=True).fit(X, y), {"n": len(y), "share_yes": float(y.mean())}
    order = rng.permutation(len(y))
    test, train = order[: int(test_share * len(y))], order[int(test_share * len(y)):]
    model = Logistic(degree, lam).fit(X[train], y[train])
    p = model.predict_proba(X[test])
    majority = max(y[train].mean(), 1 - y[train].mean())
    score = {"n": len(y), "share_yes": float(y.mean()),
             "accuracy": float(np.mean((p >= 0.5) == y[test])),
             "baseline": float(majority), "auc": auc(y[test], p)}
    return Logistic(degree, lam).fit(X, y), score


def auc(y, score):
    """Area under the ROC curve (probability that a random acceptor scores above a random
    decliner), by ranks; NaN if the test set has one class only."""
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    from scipy.stats import rankdata
    ranks = rankdata(score)                        # ties get their average rank
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
