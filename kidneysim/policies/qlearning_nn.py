"""Q-learning with a small neural network (fitted double Q-iteration with an MLP).

Same idea as qlearning.py (double Q-learning with a table), but Q(decline | state) is a
network instead of one value per wait bin. Why:
  (a) a network generalizes to waits that patients of this type never reach, instead of
      copying the nearest observed bin;
  (b) it can use the state of the list: offers come in bursts (several kidneys while one is
      near the top), which a value per wait cannot see (Bellman assumes random arrivals);
  (c) level 2: nu varies from patient to patient, a table per nu is no longer possible.

What is learned: Q(decline | wait, position, nu) = the value of continuing to wait. As in
qlearning.py it does not depend on the kidney declined (declining leads to the same future),
so neither d nor the kidney type are inputs. Inputs:
  - wait (years);
  - position = patients before this one in the kidney's order (log(1 + position): it spans
    0 to several hundred). Under FCFS this is the rank in the list: few patients ahead
    means a safe kidney is close;
  - nu (constant within a type at levels 0-1: the network then ignores it).

Learning, between rounds, from each patient's trajectory in the offers table (as qlearning.py):
for each DECLINED offer, the next thing that happened to that patient gives the target:
  - a next offer worth v' in state s'  ->  v' if v' >= Q(s') else Q(s')   (best action)
  - left the list without a kidney     ->  0
  - censored at the horizon            ->  dropped.
Trace (Watkins' Q(lambda = 1), default): when the rule would decline the next offer too and
the patient did decline it, the target is not Q(s') but what really happened next, followed
along the trajectory until the rule would act differently. Why: with one-step targets the
value of a safe kidney travels back ONE offer per iteration, and a declining patient sees
about 90 offers before it (measured: the table needs about 300 iterations to converge). The
table can afford that, a network refitted at each iteration cannot. trace=False gives the
one-step version.
Double: two networks A and B, each fitted on half of the patients (parity of the id). A's
target decides with A and takes the value from B (and the other way round), which removes
the upward bias of max over a noisy estimate. Each round runs a few fitted Q-iterations
(targets recomputed, then at least `min_steps` Adam steps), from the previous round's weights.

Decision: accept iff u * kappa(d) >= (Q_A + Q_B) / 2 - tie, ties within 0.005 go to accepting
(see qlearning.py). Exploration in training: the same as qlearning.py (random declines, 10%
x 0.7 per round, and 5% explorer patients drawn per round from the id).

Probe situations (diagnostics, Bellman's policy_values) have no list position: they carry no
"patient" field and position 0. For them the policy uses the median position at which this
type receives offers of that kind at that wait (`ref_pos`, measured each round).
"""
import numpy as np
from .qlearning import QLearning, fill_unseen
from ..engine import EXITED
from ..offers import available_offers, offer_values
from ..setting import kappa
from ..nn import MLP


def features(wait, position, nu):
    """Network inputs, one row per situation."""
    return np.column_stack([wait, np.log1p(position), nu])


class NeuralQLearning(QLearning):
    needs_offers = True

    def __init__(self, type_index, params, start="accept_all", iterations=5, min_steps=200,
                 max_transitions=200000, hidden=32, lr=3e-3, trace=True, **kw):
        super().__init__(type_index, params, start=start, **kw)
        init = 0.0 if start == "accept_all" else 1.0     # value of waiting before any data
        self.nets = [MLP(3, hidden, lr, seed=1000 + 2 * type_index, init_output=init),
                     MLP(3, hidden, lr, seed=1001 + 2 * type_index, init_output=init)]
        self.iterations, self.min_steps = iterations, min_steps
        self.trace = trace
        self.max_transitions = max_transitions
        self.rng = np.random.default_rng(500 + type_index)   # subsampling only
        # median position of the offers this type receives, per (kidney safe / risky, wait bin)
        self.ref_pos = np.zeros((2, len(self.bins)))

    # --- the value of waiting ---------------------------------------------------------------
    def q(self, wait, position, nu):
        X = features(wait, position, nu)
        return (self.nets[0].predict(X) + self.nets[1].predict(X)) / 2

    def reference_position(self, risky, wait):
        b = np.minimum((np.asarray(wait) / self.bin_width).astype(int), len(self.bins) - 1)
        return self.ref_pos[np.asarray(risky).astype(int), b]

    def decide(self, obs, rng):
        u = np.where(obs["risky"], obs["nu"], 1.0)
        value = u * kappa(obs["d"], self.eta)
        if self.noise > 0:
            value = value + self.noise * rng.standard_normal(len(value))
        # a real offer from the engine carries the patient id and its true position
        pos = obs["position"] if "patient" in obs else self.reference_position(obs["risky"], obs["wait"])
        accept = value >= self.q(obs["wait"], pos, obs["nu"]) - self.tie
        if self.mode == "train":                      # exploration, as in qlearning.py
            if self.decline_explore > 0:
                accept &= rng.random(len(accept)) >= self.decline_explore
            if self.explorers > 0 and "patient" in obs:
                fresh_safe = ~obs["risky"] & (obs["d"] == 0)
                accept &= ~self.is_explorer(obs["patient"]) | fresh_safe
        return accept

    def curve(self):
        """Q on the wait bins, at the usual position of a RISKY offer and this type's nu:
        stored as self.V for threshold(), state() and changed() (inherited)."""
        n = len(self.bins)
        return self.q(self.bins, self.ref_pos[1], np.full(n, self.nu))

    # --- learning ---------------------------------------------------------------------------
    def trajectories(self, batch):
        """Every offer this type really had, ordered by patient then time, with what the
        targets need: state, value, declined, whether the same patient had a next offer, and
        whether a patient's last offer was followed by an exit (target 0) or censoring."""
        parts = []
        for inst, raw in batch:
            o = available_offers(raw, self.params, self.j, after=-np.inf)
            order = np.lexsort((o["time"], o["patient"]))          # by patient, then time
            o = {f: v[order] for f, v in o.items()}
            same_next = np.append(o["patient"][1:] == o["patient"][:-1], False)
            parts.append({"x": features(o["wait"], o["position"], o["nu"]),
                          "value": offer_values(o, self.params.eta),
                          "declined": ~o["accepted"], "same_next": same_next,
                          "exited": raw["patients"]["status"][o["patient"]] == EXITED,
                          "late": o["time"] > self.warmup, "patient": o["patient"]})
        return {f: np.concatenate([q[f] for q in parts]) for f in parts[0]}

    def targets(self, t, q_decide, q_value):
        """Target for every DECLINED offer i (NaN where unknown). Next offer j = i + 1:
          - no next offer: 0 if the patient exited, unknown if censored;
          - the rule (q_decide) would accept j: v_j;
          - the patient accepted j but the rule would decline it: q_value(s_j) (bootstrap);
          - both decline j (trace): the target of j itself, i.e. what really happened later.
        With trace=False the last case bootstraps too (one-step Q-learning)."""
        n = len(t["value"])
        j = np.minimum(np.arange(n) + 1, n - 1)
        v_next = t["value"][j]
        take = v_next >= q_decide[j]
        resolved = np.where(take, v_next, q_value[j])
        resolved = np.where(t["same_next"], resolved, np.where(t["exited"], 0.0, np.nan))
        if not self.trace:
            return resolved
        follow = t["same_next"] & ~take & t["declined"][j]       # pass through to j's target
        stop = np.where(follow, n, np.arange(n))                  # first index not passing through
        first_stop = np.minimum.accumulate(stop[::-1])[::-1]
        return resolved[np.minimum(first_stop, n - 1)]

    def update_reference_positions(self, batch):
        pos, risky, wait = [], [], []
        for _, raw in batch:
            o = available_offers(raw, self.params, self.j)
            pos.append(o["position"]), risky.append(o["risky"]), wait.append(o["wait"])
        pos, risky, wait = np.concatenate(pos), np.concatenate(risky), np.concatenate(wait)
        b = np.minimum((wait / self.bin_width).astype(int), len(self.bins) - 1)
        for k in (0, 1):
            med = np.full(len(self.bins), np.nan)
            for i in np.unique(b[risky == k]):
                med[i] = np.median(pos[(risky == k) & (b == i)])
            if not np.isnan(med).all():
                self.ref_pos[k] = fill_unseen(med)

    def fitted_q(self, t):
        """Fitted double Q-iteration on the round's trajectories (warm start): A's targets
        decide with A and take values from B, and the other way round. Each net is fitted
        on half of the patients, at most max_transitions rows, `min_steps` Adam steps."""
        rows = np.flatnonzero(t["declined"] & t["late"])
        A, B = self.nets
        for _ in range(self.iterations):
            qa, qb = A.predict(t["x"]), B.predict(t["x"])
            for net, target in ((A, self.targets(t, qa, qb)), (B, self.targets(t, qb, qa))):
                mine = rows[(t["patient"][rows] % 2 == (0 if net is A else 1))
                            & ~np.isnan(target[rows])]
                if len(mine) > self.max_transitions // 2:
                    mine = self.rng.choice(mine, self.max_transitions // 2, replace=False)
                if len(mine) >= self.min_visits:
                    batches = int(np.ceil(len(mine) / 1024))             # Adam steps per epoch
                    epochs = max(1, int(np.ceil(self.min_steps / batches)))
                    net.fit(t["x"][mine], target[mine], epochs=epochs)

    def update(self, batch):
        t = self.trajectories(batch)
        if (t["declined"] & t["late"]).sum() >= 2 * self.min_visits:
            self.update_reference_positions(batch)
            old = [net.get_weights() for net in self.nets]
            self.fitted_q(t)
            for net, w in zip(self.nets, old):        # damping: step = 0.5 as in qlearning.py
                net.blend(w, self.step)
            self.V = self.curve()
        self.salt += 1
        self.decline_explore *= self.decay
