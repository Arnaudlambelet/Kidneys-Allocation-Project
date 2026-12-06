"""Bellman best response (benchmark, simulation guide Section 4, option 2; CLAUDE.md step 8).

Model-based: from one round of simulations, estimate the environment a patient of this
type faces, then compute the OPTIMAL rule by backward induction.

Waiting time is cut into bins of width w. In bin b we measure, for this type:
  E_b   = patient-years spent at waits in bin b (exposure),
  {v_i} = values u * kappa(d) of the offers really available to these patients in bin b.
Offers then arrive at rate n_b / E_b, and a patient leaves the list at rate delta (known).
V_b = value of still waiting at the start of bin b. Inside the bin the patient accepts the
offers above a cutoff c; with A = (number of offers >= c) / E_b and S = (sum of those
values) / E_b, the exact value for a bin of length w with constant rates is

    V_b(c) = S / (A + delta) * (1 - exp(-(A + delta) w))  +  exp(-(A + delta) w) * V_{b+1}

and V_b = max over cutoffs c (accept the k best offers, k = 0, 1, 2, ...).
Beyond the longest wait observed, the last bin's rates are kept forever (stationary tail).

Pooling: when the mechanism treats every type alike (FCFS, batch), the offers a patient
receives depend on the wait, not on the type. Then E_b and the offers are pooled over ALL
patients, and valued with this type's nu. This matters: in equilibrium 1 almost no
unhealthy patient waits beyond 0.6 years (they accept risky kidneys before), so their own
data say nothing about the safe kidneys that arrive at 1.4 years, while the healthy
patients' data do. With a mechanism that treats types differently, only own data are used.
The decision rule is then the same as everywhere else: accept iff u * kappa(d) >= V(wait).

Differences with the other learners:
  - LearnedThreshold estimates the value of waiting under its OWN current rule (on-policy);
  - Bellman computes the value of waiting under the BEST rule, using delta (model-based);
  - Q-learning (qlearning.py) learns that best value from trajectories alone (model-free).
"""
import numpy as np
from .threshold import LearnedThreshold
from ..offers import available_offers, offer_values, exposure
from ..mechanisms import MECHANISMS


def solve_values(edges, expo, offer_bin, offer_value, delta, accept=None, min_exposure=1.0,
                 weight=None):
    """Backward induction over the bins. Returns V (one value per bin).

    accept = None: best response (optimal cutoff in each bin).
    accept = bool array (one per offer): value of THAT rule (policy evaluation), same model.
    weight = how many offers each entry stands for (default 1; a histogram passes counts)."""
    weight = np.ones(len(offer_value)) if weight is None else np.asarray(weight, float)
    n_bins = len(edges) - 1
    w = np.diff(edges)
    V = np.zeros(n_bins)
    valid = np.flatnonzero(expo >= min_exposure)
    if len(valid) == 0:
        return V
    last = valid[-1]

    def bin_value(b, v_next, stationary=False):
        here = offer_bin == b
        vals, wts = offer_value[here], weight[here]
        if accept is not None:
            took = accept[here]
            A = np.array([wts[took].sum()]) / expo[b]
            S = np.array([(wts * vals)[took].sum()]) / expo[b]
        else:
            order = np.argsort(vals)[::-1]           # accept the best offers first
            vals, wts = vals[order], wts[order]
            A = np.concatenate([[0.0], np.cumsum(wts)]) / expo[b]
            S = np.concatenate([[0.0], np.cumsum(wts * vals)]) / expo[b]
        r = A + delta
        if stationary:                               # same rates forever
            return np.max(S / r)
        stay = np.exp(-r * w[b])
        return np.max(S / r * (1 - stay) + stay * v_next)

    tail = bin_value(last, 0.0, stationary=True)
    V[last + 1:] = tail
    v_next = tail
    for b in range(last, -1, -1):
        if expo[b] <= 0:                             # nobody there: only exits
            V[b] = np.exp(-delta * w[b]) * v_next
        else:
            V[b] = bin_value(b, v_next)
        v_next = V[b]
    return V


class Bellman(LearnedThreshold):
    """Best response of one patient type to the environment.

    As a benchmark (diagnostics): fitted once, to the final environment (memory = 0).
    In training: fictitious play. The environment is the AVERAGE of the past rounds
    (each round's offers kept as a histogram of values per wait bin; old rounds weigh
    `memory` times less per round). Pure best response to the last round alone cycles in
    AJQ's Example 1: eps = 0.46 sits at the knife edge between equilibria 1 and 2, and the
    list flips between them every round (measured: discards 0% / 100% / 0% / ...)."""

    needs_offers = True
    VALUE_BINS = 400                                  # histogram resolution for offer values

    def __init__(self, type_index, params, start="accept_all", step=1.0, memory=0.9, **kw):
        super().__init__(type_index, params, start=start, step=step, **kw)
        self.memory = memory
        self.expo_sum = np.zeros(len(self.bins))
        self.hist = np.zeros((len(self.bins), self.VALUE_BINS))       # offer counts
        self.hist_value = np.zeros((len(self.bins), self.VALUE_BINS))  # sum of their values
        self.delta = params.patient_types[type_index].delta
        self.params = params
        self.edges = np.append(self.bins, self.bins[-1] + self.bin_width)
        # pool every type's offers when the mechanism does not look at the type
        self.pool = getattr(MECHANISMS[params.mechanism], "type_blind", False)

    def environment(self, batch):
        """Exposure per bin, and the available offers (bin + observation fields), pooled
        over the batch (and over types when the mechanism is type-blind)."""
        who = None if self.pool else self.j
        expo = np.zeros(len(self.bins))
        parts = []
        for inst, raw in batch:
            expo += exposure(inst, raw, self.params, who, self.edges)
            parts.append(available_offers(raw, self.params, who))
        o = {f: np.concatenate([q[f] for q in parts]) for f in parts[0]}
        o["bin"] = np.minimum((o["wait"] / self.bin_width).astype(int), len(self.bins) - 1)
        return expo, o

    def best_values(self, batch):
        expo, o = self.environment(batch)
        v = offer_values(o, self.params.eta, nu=self.nu)
        return solve_values(self.edges, expo, o["bin"], v, self.delta)

    def policy_values(self, batch, policy, rng=None):
        """Value, in the same model, of another rule `policy` for this type: its answers to
        the same offers (decide() stores nothing, so asking it is safe)."""
        expo, o = self.environment(batch)
        obs = {"patient_type": np.full(len(o["wait"]), self.j), "nu": np.full(len(o["wait"]), self.nu),
               "risky": o["risky"], "d": o["d"], "wait": o["wait"], "position": np.zeros(len(o["wait"]), int)}
        accept = policy.decide(obs, rng or np.random.default_rng(0))
        v = offer_values(o, self.params.eta, nu=self.nu)
        return solve_values(self.edges, expo, o["bin"], v, self.delta, accept=accept)

    def changed(self, old_state, tol=0.01):
        return (old_state["threshold"] != self.threshold()
                or bool(np.mean(np.abs(self.V - old_state["V"])) > tol))

    def update(self, batch):
        """Fictitious play: add this round's environment to the (decayed) average, then
        best-respond to the average."""
        expo, o = self.environment(batch)
        v = offer_values(o, self.params.eta, nu=self.nu)
        k = np.minimum((v * self.VALUE_BINS).astype(int), self.VALUE_BINS - 1)
        self.expo_sum = self.memory * self.expo_sum + expo
        self.hist *= self.memory
        self.hist_value *= self.memory
        np.add.at(self.hist, (o["bin"], k), 1.0)
        np.add.at(self.hist_value, (o["bin"], k), v)
        b, k = np.nonzero(self.hist)
        mean_v = self.hist_value[b, k] / self.hist[b, k]
        new = solve_values(self.edges, self.expo_sum, b, mean_v, self.delta, weight=self.hist[b, k])
        self.V = (1 - self.step) * self.V + self.step * new
