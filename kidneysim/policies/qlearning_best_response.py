"""Q-learning (simulation guide Section 4, option 3). Model-free.

A patient facing an offer chooses accept or decline.
  - Q(accept) = u * kappa(d): the reward is immediate and known (the patient's utility).
  - Q(decline) = what waiting is worth from there. Declining leads to the same future
    whatever kidney was declined (Segura, Sec. 4), so Q(decline) depends only on the wait:
    one table entry per wait bin (an "afterstate" value). This is the only thing to learn.
  Rule: accept iff u * kappa(d) >= Q(decline, wait) - tie, as for Bellman but with ties
  (within `tie` = 0.005, about the estimation noise) going to ACCEPTING. Why: between 0.2
  and 0.45 years an unhealthy patient's "decline now, take the next risky kidney" is worth
  0.599 against 0.600 for accepting now. Noise of +0.002 made the table decline; at the
  next offer it was in the same tie and declined again, and so on: the patient drifted to
  "decline everything" (worth 0.56). Measured in a fixed world: welfare 0.467 vs 0.495 for
  Bellman's rule, before this fix.

Learning, between rounds, from each patient's trajectory in the offers table (no model,
no delta: exits are seen in the data, as a final reward 0). For each offer the patient
DECLINED at wait t, the next thing that happened to them gives the Q-learning target:
  - a next offer, worth v', at wait t'  ->  target = max(v', Q(decline, t'))   (best action)
  - they left the list without a kidney ->  target = 0
  - still waiting at the horizon (censored) -> no target, the transition is dropped.
Offers the patient accepted give no decline transition (we never see what would have come
next). This is off-policy: the target uses the BEST next action, not the one taken, so
Q learns the optimal value, unlike LearnedThreshold (value of its own rule).

Each round runs fitted Q-iteration on that round's transitions (every target recomputed
with the current table until it stops moving; within a round this is alpha = 1/visits),
then moves the table a `step` towards the result, as the other learners do. It is DOUBLE
Q-learning (two tables, see fitted_q): plain Q-learning's upward bias was measured here.

Gamma = 1: impatience comes only from the risk of leaving (delta), as in the papers.
Exploration (train mode only), two kinds, both by DECLINING (declining never creates a
transplant, so it cannot dissolve congestion, unlike accepting at random):
  - `explore` = 10% of the offers the rule would accept are declined at random, times
    `decay` after each round (10%, 7%, 4.9%, ...). Without it a table started at "accept
    everything" never sees a decline, so it never learns; kept up, it distorts the world it
    learns from (measured at eps = 0.6: safe kidneys came at 1.83 years instead of 1.44);
  - `explorers` = 5% of the patients (drawn again each round from their id) accept only a
    fresh safe kidney. Without them, waits that no patient of this type reaches stay
    unknown: in equilibrium 1 no unhealthy patient waits past 0.7 years, so the table
    cannot learn that a safe kidney comes at 1.4 years and that declining a risky one at
    0.5 years pays (AJQ's threshold 0.41; Bellman finds it by pooling types).
Limit: waits that no patient of this type reaches have no data. They take the value of the
nearest observed wait; Bellman, which can pool every type's offers, does better there.
"""

# Arnaud's QLearning class, copied unchanged from his reference code (kidneysim/policies/qlearning.py),
# selected with qlearning_target = best_response. His file imports available_offers and offer_values
# from his offers.py, whose available_offers differs from ours (ours returns a mask): the two functions
# are copied unchanged below, the only change to his file. Its exploration (10% random declines x 0.7
# per round, 5% explorers redrawn each round who accept only fresh safe kidneys) is set by his
# constructor defaults, so params.explorers and params.random_declines must stay 0 with it.
import numpy as np
from .threshold import LearnedThreshold
from ..engine import EXITED, WAITING
from ..setting import kappa


class QLearning(LearnedThreshold):
    needs_offers = True

    def __init__(self, type_index, params, start="accept_all", step=0.5, explore=0.1,
                 decay=0.7, explorers=0.05, min_visits=20, tie=0.005, **kw):
        super().__init__(type_index, params, start=start, step=step, **kw)
        self.params = params
        self.decline_explore = explore
        self.decay = decay
        self.explorers = explorers
        self.min_visits = min_visits
        self.salt = 0                                     # changes each round
        self.tie = tie

    def is_explorer(self, patient):
        """Same answer for a patient during a round, a new draw each round (no rng used)."""
        # Fibonacci hashing of the id shifted by a round-dependent offset: the fraction part
        # is spread evenly, and a new offset gives a new, unrelated set of explorers
        shifted = np.asarray(patient, np.uint64) + np.uint64(self.salt * 104729 + 13)
        h = (shifted * np.uint64(2654435761)) % np.uint64(2 ** 32)
        return h.astype(float) / 2 ** 32 < self.explorers

    def value(self, wait):
        """The value of waiting used to decide, lowered by `tie` (ties go to accepting)."""
        return super().value(wait) - self.tie

    def threshold(self):
        refuse = np.flatnonzero(self.V - self.tie > self.nu)
        return self.bins[refuse[0]] if len(refuse) else np.inf

    def decide(self, obs, rng):
        accept = super().decide(obs, rng)                 # explore = 0 in the parent
        if self.mode == "train":
            if self.decline_explore > 0:
                accept &= rng.random(len(accept)) >= self.decline_explore
            if self.explorers > 0 and "patient" in obs:
                fresh_safe = ~obs["risky"] & (obs["d"] == 0)
                accept &= ~self.is_explorer(obs["patient"]) | fresh_safe
        return accept

    def transitions(self, batch):
        """(bin of the declined offer, next offer's bin and value, kind) for every declined
        offer of this type. kind: 1 = a next offer exists, 0 = exited (target 0)."""
        out = {"bin": [], "next_bin": [], "next_value": [], "has_next": [], "patient": []}
        n = len(self.bins)
        for inst, raw in batch:
            o = available_offers(raw, self.params, self.j, after=-np.inf)
            order = np.lexsort((o["time"], o["patient"]))         # by patient, then time
            o = {f: v[order] for f, v in o.items()}
            value = offer_values(o, self.params.eta)
            b = np.minimum((o["wait"] / self.bin_width).astype(int), n - 1)
            same_next = np.append(o["patient"][1:] == o["patient"][:-1], False)
            status = raw["patients"]["status"][o["patient"]]
            declined = ~o["accepted"] & (o["time"] > self.warmup)
            # last offer of a patient, declined: exited -> 0, censored -> dropped
            keep = declined & (same_next | (status == EXITED))
            nxt = np.minimum(np.arange(len(b)) + 1, len(b) - 1)
            out["bin"].append(b[keep])
            out["next_bin"].append(b[nxt][keep])
            out["next_value"].append(value[nxt][keep])
            out["has_next"].append(same_next[keep])
            out["patient"].append(o["patient"][keep])
        return {f: np.concatenate(v) for f, v in out.items()}

    VALUE_BINS = 400                                  # resolution for grouping next values

    def _groups(self, t, rows):
        """Group the transitions `rows` by (bin, next bin, next value rounded to 1/400): the
        targets only depend on those, so an iteration runs over a few thousand groups
        instead of millions of transitions. Exits (target 0) only count in the visits."""
        n = len(self.bins)
        visits = np.bincount(t["bin"][rows], minlength=n)
        h = rows & t["has_next"]
        k = np.minimum((t["next_value"][h] * self.VALUE_BINS).astype(int), self.VALUE_BINS - 1)
        key = (t["bin"][h] * n + t["next_bin"][h]) * self.VALUE_BINS + k
        groups, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
        return {"visits": visits, "bin": groups // self.VALUE_BINS // n,
                "next": groups // self.VALUE_BINS % n, "count": count,
                "value": np.bincount(inverse, weights=t["next_value"][h]) / count}

    def fitted_q(self, t, tol=1e-7, max_iter=2000):
        """Double Q-learning (van Hasselt, 2010), fitted on the round's transitions.

        Plain Q-learning overestimates: its target max(v', Q(t')) takes the max of a NOISY
        estimate, which is biased upwards, and the bias chains from wait to wait. Here the
        value of waiting is close to nu over a whole range of waits, so this small bias
        flipped a long stretch of decisions (measured: plain Q-learning did as badly as
        "never accept a risky kidney", 0.467 vs 0.495 for Bellman). Fix: two tables, A and B,
        each fitted on half of the patients (by id). A's target decides with A but takes
        the value from B, and the other way round:
            target_A = v'        if v' >= Q_A(t')    else Q_B(t')
        The decision rule uses the mean of the two tables."""
        n = len(self.bins)
        half = (t["patient"] % 2 == 0)
        gA, gB = self._groups(t, half), self._groups(t, ~half)
        seenA, seenB = gA["visits"] >= self.min_visits / 2, gB["visits"] >= self.min_visits / 2
        if not (seenA.any() and seenB.any()):
            return None
        QA, QB = self.V.copy(), self.V.copy()

        def fit(g, seen, Q_decide, Q_value):
            take = g["value"] >= Q_decide[g["next"]]
            target = np.where(take, g["value"], Q_value[g["next"]]) * g["count"]
            mean = np.bincount(g["bin"], weights=target, minlength=n) / np.maximum(g["visits"], 1)
            return fill_unseen(np.where(seen, mean, np.nan))

        for _ in range(max_iter):
            newA, newB = fit(gA, seenA, QA, QB), fit(gB, seenB, QB, QA)
            moved = max(np.max(np.abs(newA - QA)), np.max(np.abs(newB - QB)))
            QA, QB = newA, newB
            if moved < tol:
                break
        return (QA + QB) / 2

    def update(self, batch):
        Q = self.fitted_q(self.transitions(batch))
        if Q is not None:
            self.V = (1 - self.step) * self.V + self.step * Q
        self.salt += 1
        self.decline_explore *= self.decay

    def changed(self, old_state, tol=0.01):
        """Still learning while V moves by more than `tol` on average (the threshold alone
        misses changes in the middle of V, which decide at other waits)."""
        return (old_state["threshold"] != self.threshold()
                or bool(np.mean(np.abs(self.V - old_state["V"])) > tol))


def fill_unseen(q):
    """Bins without data take the value of the nearest observed bin (before the first
    observed bin: that bin; after the last: the last; in between: the next observed)."""
    seen = np.flatnonzero(~np.isnan(q))
    idx = np.searchsorted(seen, np.arange(len(q)))
    return q[seen[np.minimum(idx, len(seen) - 1)]]


# ---- from Arnaud's offers.py, unchanged

def available_offers(raw, params, type_index=None, after=None):
    """Offers that patients of this type (None = every type) could really have taken, after
    time `after` (default: the warm-up). Returns a dict of arrays: patient, patient_type,
    time, wait, d, risky, nu, accepted, position, kclass (quality class) and u (value when fresh).

    An offer is NOT available if the kidney went, in the same round, to someone earlier in
    the order (batch offers): even by accepting, this patient would not have got it.
    accepted = what the patient's policy answered (True for the winner and for anyone who
    would have accepted)."""
    o = raw["offers"]
    if not o:
        raise ValueError("this needs the offers table: simulate(..., record_offers=True)")
    after = params.warmup if after is None else after
    kid, pos, d = o["kidney"], o["position"], o["d"]

    # where the kidney was taken: the winner's position and round, per kidney
    recipient = raw["kidneys"]["recipient"]
    n_k = len(recipient)
    win_pos, win_d = np.full(n_k, np.inf), np.full(n_k, -1)
    is_winner = o["patient"] == recipient[kid]
    win_pos[kid[is_winner]] = pos[is_winner]
    win_d[kid[is_winner]] = d[is_winner]
    available = ~((d == win_d[kid]) & (pos > win_pos[kid]))

    keep = available & (o["time"] > after)
    if type_index is not None:
        keep &= o["patient_type"] == type_index
    # position = patients before this one in the kidney's order (NeuralQLearning's list state)
    fields = ("patient", "patient_type", "time", "wait", "d", "risky", "nu", "accepted", "position",
              "kclass", "u")
    return {f: o[f][keep] for f in fields if f in o}


def offer_values(offers, eta, nu=None, values=None):
    """u * kappa(d), with u the value of the kidney when fresh:
      - default: the value for the patient who got the offer (u = 1 safe, nu risky; or the
        class value with graded quality);
      - values (one per quality class, setting.value_table(params)[j]): the value for type j,
        to value other patients' offers for this type (pooled Bellman);
      - nu: the same for safe / risky only (u = 1 safe, nu risky)."""
    if values is not None:
        u = np.asarray(values, float)[offers["kclass"]]
    elif nu is not None:
        u = np.where(offers["risky"], nu, 1.0)
    else:
        u = offers["u"] if "u" in offers else np.where(offers["risky"], offers["nu"], 1.0)
    return u * kappa(offers["d"], eta)
