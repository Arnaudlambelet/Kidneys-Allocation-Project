"""Learned threshold: a patient learns what waiting is worth, and accepts a risky
kidney only if it is worth more than continuing to wait.

For each waiting time t, the policy keeps V(t) = average final utility of patients
of its type who were still on the list after waiting t (Monte Carlo estimate).
  - safe kidney  -> always accept (worth 1, nothing is better)
  - risky kidney -> accept if nu >= V(wait)
After each round V is re-estimated from what happened, so the policy improves.
This gives a threshold on waiting time: accept a risky kidney if wait < X.

Assumes one value of nu per type (level 0): threshold() compares V with that nu.
"""
import numpy as np
from .base import Policy
from ..engine import WAITING


class LearnedThreshold(Policy):
    def __init__(self, type_index, params, start="accept_all",
                 bin_width=0.05, max_wait=15.0, explore=0.0, step=0.5):
        self.j = type_index
        self.nu = params.patient_types[type_index].nu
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
        accept = ~obs["risky"] | (obs["nu"] >= self.value(obs["wait"]))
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

    def state(self):
        return {"V": self.V.copy(), "threshold": self.threshold()}

    def changed(self, old_state):
        # V moves a little every round; what matters is whether the decisions change
        return old_state["threshold"] != self.threshold()
