"""Screening: offer the kidney first to the patients who would accept it, skip the others.

What deteriorates a kidney is the time spent offering it to patients who decline: each round is
one more unit of d. Order: the patients predicted to accept a fresh kidney (FCFS order among
them), then all the others (FCFS order). A right prediction: the kidney is accepted at d = 0.
A wrong one: one round is lost. If every predicted acceptor declines, the others are asked as
under FCFS. Priority is kept among those who accept; patients still decide freely. With
params.batch_size = k > 1 the predicted acceptors are asked k at a time.

Oracle (upper bound): asks each patient's own rule in advance (start_world gives it the policies
of the simulation). Unrealistic, it says how far screening can go.
Predictor (realistic): a logistic regression per (medical type, kidney type) on the wait and the
declines so far. The medical type is the departure rate delta, so a small test group with the same
delta as a type is predicted with that type's model (surrogate.Logistic, polynomial features), retrained after every round on the
available offers (who accepted what), evaluated for a fresh kidney. It sees the medical type,
never nu nor the exit time. In train mode a share params.screening_explore of the kidneys is
offered plain FCFS, so patients predicted to decline are still observed.
"""
import numpy as np
from scipy.stats import rankdata
from .fcfs import FCFS
from ..offers import available_offers
from ..surrogate import Logistic, Constant
from ..compatibility import patient_fields


class Screening(FCFS):
    type_blind = False                    # the order depends on the (predicted) decisions
    offers_depend_on_decisions = True
    def __init__(self, params, seed=12345):
        super().__init__(params)
        self.batch_size = int(params.batch_size)
        self.explore = params.screening_explore
        self.rng = np.random.default_rng(seed)     # its own stream: does not shift the engine's

    def predict(self, kidney, waiting, instance, time):
        """Bool array over `waiting`: would this patient accept this kidney, fresh?"""
        raise NotImplementedError

    def order(self, kidney, waiting, instance, time):
        if len(waiting) == 0 or (self.mode == "train" and self.rng.random() < self.explore):
            return waiting                         # plain FCFS (exploration)
        yes = self.predict(kidney, waiting, instance, time)
        return np.concatenate([waiting[yes], waiting[~yes]])


class Oracle(Screening):
    policies = ()

    def start_world(self, params, policies):
        self.policies = policies
    def predict(self, kidney, waiting, instance, time):
        n = len(waiting)
        obs = {"patient_type": instance.p_type[waiting], "nu": instance.p_nu[waiting],
               "risky": np.full(n, instance.k_risky[kidney]), "d": np.zeros(n, int),
               "wait": time - instance.p_arrival[waiting], "position": np.zeros(n, int),
               "patient": waiting, **patient_fields(instance, waiting, self.params)}
        yes = np.ones(n, bool)                     # a type without a rule: no screening
        for j, pol in enumerate(self.policies):
            rows = obs["patient_type"] == j
            if rows.any():
                mode = getattr(pol, "mode", "eval")
                pol.mode = "eval"                  # the rule itself, without exploration
                yes[rows] = pol.decide({f: v[rows] for f, v in obs.items()}, self.rng)
                pol.mode = mode
        return yes


class Predictor(Screening):
    needs_offers = True

    def __init__(self, params, seed=12345, degree=2, lam=1e-4, max_rows=200000):
        super().__init__(params, seed)
        self.threshold = params.screen_threshold   # predicted acceptor if P(accept) >= threshold
        self.degree, self.lam, self.max_rows = degree, lam, max_rows
        self.models, self.quality = {}, {}         # (delta, risky) -> classifier, held-out scores
        self.next_round_scores = []                # one row per round, type and kidney type (see update)
        self.rounds_seen = 0
        self.deltas = [t.delta for t in params.patient_types]    # medical type of each type index

    def start_world(self, params, policies):
        self.deltas = [t.delta for t in params.patient_types]

    def predict(self, kidney, waiting, instance, time):
        yes = np.ones(len(waiting), bool)          # no model (yet): no screening
        risky = bool(instance.k_risky[kidney])
        wait, types = time - instance.p_arrival[waiting], instance.p_type[waiting]
        for j in np.unique(types):
            model = self.models.get((self.deltas[j], risky))
            if model is not None:
                rows = types == j
                X = np.column_stack([wait[rows], np.zeros(rows.sum())])     # fresh: d = 0
                p = model.predict_proba(X) if hasattr(model, "predict_proba") else model.predict(X)
                yes[rows] = p >= self.threshold
        return yes

    def update(self, batch):
        parts = []
        for _, raw in batch:
            keep = available_offers(raw)
            parts.append({f: raw["offers"][f][keep] for f in ["patient_type", "risky", "wait", "d", "accepted"]})
        o = {f: np.concatenate([q[f] for q in parts]) for f in parts[0]}
        self.score_next_round(o)
        # one model per medical type: types with the same delta (the sub-types of compatibility,
        # a test group) are pooled
        delta = np.asarray(self.deltas)[o["patient_type"]]
        for d in np.unique(delta):
            for risky in (False, True):
                rows = np.flatnonzero((delta == d) & (o["risky"] == risky))
                if len(rows) < 50:
                    continue
                if len(rows) > self.max_rows:
                    rows = self.rng.choice(rows, self.max_rows, replace=False)
                X = np.column_stack([o["wait"][rows], o["d"][rows] / self.params.lambda_p])
                y = o["accepted"][rows].astype(float)
                key = (d, risky)
                self.models[key], self.quality[key] = fit_scored(
                    X, y, self.degree, self.lam, self.rng)

    def score_next_round(self, o):
        """Score the models fitted after the previous round on this round's offers, which they
        never saw (held out in time): AUC, accuracy and Brier score per type and kidney type."""
        self.rounds_seen += 1                      # training round of these offers
        for j in np.unique(o["patient_type"]):
            for risky in (False, True):
                model = self.models.get((self.deltas[j], risky))
                rows = (o["patient_type"] == j) & (o["risky"] == risky)
                if model is None or rows.sum() == 0:
                    continue
                X = np.column_stack([o["wait"][rows], o["d"][rows] / self.params.lambda_p])
                y = o["accepted"][rows].astype(float)
                p = model.predict_proba(X) if hasattr(model, "predict_proba") else model.predict(X)
                self.next_round_scores.append({
                    "round": self.rounds_seen, "patient_type": int(j), "risky": risky, "n": int(rows.sum()),
                    "share_yes": float(y.mean()), "auc": auc(y, p),
                    "accuracy": float(np.mean((p >= 0.5) == y)), "brier": float(np.mean((p - y) ** 2))})

    def state(self):
        return {"quality": dict(self.quality)}


def fit_scored(X, y, degree, lam, rng, test_share=0.2):
    """Fit on 80%, score on the held-out 20% (accuracy, AUC, majority baseline), then refit on
    everything. A single class gives a constant predictor."""
    if y.min() == y.max():
        return Constant(classify=True).fit(X, y), {"n": len(y), "share_yes": float(y.mean())}
    order = rng.permutation(len(y))
    test, train = order[: int(test_share * len(y))], order[int(test_share * len(y)):]
    model = Logistic(degree, lam).fit(X[train], y[train])
    p = model.predict_proba(X[test])
    score = {"n": len(y), "share_yes": float(y.mean()),
             "accuracy": float(np.mean((p >= 0.5) == y[test])),
             "baseline": float(max(y[train].mean(), 1 - y[train].mean())), "auc": auc(y[test], p)}
    return Logistic(degree, lam).fit(X, y), score


def auc(y, score):
    """Area under the ROC curve: probability that a random acceptor scores above a random
    decliner (ranks); NaN if the test set has one class only."""
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    ranks = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
