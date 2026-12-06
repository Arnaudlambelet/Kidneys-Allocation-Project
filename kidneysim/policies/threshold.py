"""Learned threshold: a patient learns what waiting is worth, and accepts a kidney
only if it is worth more than continuing to wait.

For each waiting time t, the policy keeps V(t) = average final utility of patients
of its type who were still on the list after waiting t (Monte Carlo estimate).
A kidney offered after d rounds of declines is worth u * kappa(d), with u = 1 (safe)
or nu (risky) and kappa(d) = exp(-eta * d) (level 1: deterioration). The rule is
    accept  iff  u * kappa(d) >= V(wait)
(the value of declining does not depend on the kidney declined; Segura, Section 4).
  - level 0 (eta = 0): safe kidneys are always accepted, risky ones iff nu >= V(wait),
    i.e. a threshold on waiting time: accept a risky kidney if wait < X;
  - level 1 (eta > 0): a kidney is accepted only if it has not been declined too often,
    d <= max_rounds(u, wait) = ln(u / V(wait)) / eta. Safe kidneys can now be declined.
After each round V is re-estimated from what happened, so the policy improves.

Assumes one value of nu per type: threshold() and max_rounds() use that nu.
"""
import numpy as np
from .base import Policy
from ..engine import WAITING
from ..setting import kappa


class LearnedThreshold(Policy):
    def __init__(self, type_index, params, start="accept_all",
                 bin_width=0.05, max_wait=15.0, explore=0.0, step=0.5):
        self.j = type_index
        self.nu = params.patient_types[type_index].nu
        self.eta = params.eta                            # quality lost per round of declines
        # random utility shock: accept iff u kappa(d) + noise * N(0, 1) >= V(wait). It stands for
        # what the model leaves out (surgeon, center, logistics, match). 0 = deterministic.
        self.noise = getattr(params, "decision_noise", 0.0)
        self.warmup = params.warmup
        self.bins = np.arange(0, max_wait, bin_width)    # left edge of each bin
        self.bin_width = bin_width
        # starting point: V = 0 accepts every risky kidney, V = 1 refuses them all
        self.V = np.zeros(len(self.bins)) if start == "accept_all" else np.ones(len(self.bins))
        self.explore = explore   # share of risky decisions flipped at random in train mode
        self.step = step         # how far V moves towards the new estimate each round
        self.mode = "train"

    def value(self, wait):
        b = np.minimum((wait / self.bin_width).astype(int), len(self.bins) - 1)
        return self.V[b]

    def decide(self, obs, rng):
        u = np.where(obs["risky"], obs["nu"], 1.0)        # value of a fresh kidney
        value = u * kappa(obs["d"], self.eta)
        if self.noise > 0:                                # draw only when used: same results at 0
            value = value + self.noise * rng.standard_normal(len(value))
        accept = value >= self.value(obs["wait"])
        if self.mode == "train":
            flip = obs["risky"] & (rng.random(len(accept)) < self.explore)
            accept = accept ^ flip
        return accept

    def update(self, batch):
        """batch: list of (instance, raw outputs) from this round."""
        stay, utility = [], []
        for inst, raw in batch:
            p = raw["patients"]
            # censored patients (still waiting at the horizon) have no final utility yet
            mine = (inst.p_type == self.j) & (inst.p_arrival > self.warmup) & (p["status"] != WAITING)
            stay.append(p["end"][mine] - inst.p_arrival[mine])   # time spent on the list
            utility.append(p["utility"][mine])
        stay, utility = np.concatenate(stay), np.concatenate(utility)

        # V(t) = mean final utility of those still waiting after t
        order = np.argsort(stay)
        stay, utility = stay[order], utility[order]
        tail_sum = np.cumsum(utility[::-1])[::-1]          # sum of utility over stay >= index
        first = np.searchsorted(stay, self.bins, side="right")
        n_left = len(stay) - first
        seen = n_left >= 20                                # enough patients to trust it
        if not seen.any():
            return                                         # too little data: keep the old V
        new_V = np.where(seen, tail_sum[np.minimum(first, len(stay) - 1)] / np.maximum(n_left, 1), np.nan)
        # waits nobody reached yet: assume they are worth the same as the longest wait seen
        last = np.flatnonzero(seen)[-1]
        new_V[last + 1:] = new_V[last]
        self.V = (1 - self.step) * self.V + self.step * new_V

    def threshold(self):
        """X such that a risky kidney is accepted if wait < X (0 = never)."""
        refuse = np.flatnonzero(self.V > self.nu)
        return self.bins[refuse[0]] if len(refuse) else np.inf

    def max_rounds(self, risky, wait):
        """Most declines d after which a kidney is still accepted at this wait
        (inf = always accepted, -1 = never, even fresh)."""
        u = self.nu if risky else 1.0
        V = self.value(np.asarray(wait, float))
        if self.eta == 0:
            return np.where(u >= V, np.inf, -1.0)
        with np.errstate(divide="ignore"):
            d = np.log(u / V) / self.eta                  # u * exp(-eta d) >= V
        return np.where(u >= V, np.floor(d), -1.0)

    def state(self):
        return {"V": self.V.copy(), "threshold": self.threshold()}

    def changed(self, old_state, tol=0.01):
        """Did the decisions change? At level 0 only the threshold matters. At level 1 the
        accepted d moves continuously with V, so we say "changed" while V still moves by
        more than `tol` (utility units) on average over the waits. An average, because V at
        long waits rests on few patients and stays noisy."""
        if old_state["threshold"] != self.threshold():
            return True
        if self.eta == 0:
            return False
        return bool(np.mean(np.abs(self.V - old_state["V"])) > tol)
