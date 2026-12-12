"""What every patient policy must provide. One policy per patient type."""
import numpy as np
from ..engine import TRANSPLANTED


class Policy:
    needs_offers = False   # True if update() reads the offers log (train() then records it)
    explorers = 0.0        # share of explorers among this type's patients (learners set it)
    explorers_decay = 1.0  # the share is multiplied by this after every round
    explore_from = np.inf  # wait from which explorers stop following the rule (set each round)
    explorers_from_arrival = False   # True: explore_from stays 0 (params.explorers_from)
    decision_noise = 0.0   # sigma of the decision noise (learners read it from params)

    def decide(self, obs, rng):
        """Bool array, True = accept, one entry per row of obs. Stores nothing."""
        raise NotImplementedError

    def update(self, batch):
        """Learn from a round: batch = list of (instance, raw outputs). Nothing for fixed rules."""

    def changed(self, old_state):
        """Did the decision rule change since `old_state` (a previous state())? Used to stop training."""
        return False

    def accepts(self, value, wait_value, rng):
        """The rule with decision noise: accept iff value + N(0, sigma^2) >= wait_value, a fresh draw per
        offer (in training and evaluation). sigma = 0 draws nothing, so the run is unchanged."""
        if self.decision_noise > 0:
            value = value + self.decision_noise * rng.standard_normal(len(value))
        return value >= wait_value

    def set_explorers(self, params):
        """Explorer settings from params (learners call it in __init__)."""
        self.explorers, self.explorers_decay = params.explorers, params.explorers_decay
        self.explorers_from_arrival = params.explorers_from == "arrival"
        if self.explorers_from_arrival:
            self.explore_from = 0.0

    def explorers_decline(self, accept, obs):
        """Training only: the explorers, a share of the patients chosen from their id, follow the
        rule until explore_from (the wait at which their type usually gets a kidney), then accept
        nothing but fresh safe kidneys. So they still take risky kidneys early, like everybody,
        and those still waiting go on to observe the waits their type rarely reaches.
        Explorers only decline, never accept at random (lesson 2), and they decline only late:
        refusing risky kidneys early would congest the list (at level 1, 2.5% of the patients
        refusing every risky kidney tips it). With explorers_from = "arrival" (Arnaud's) they accept
        only fresh safe kidneys from their arrival on."""
        if self.mode != "train" or self.explorers == 0 or "patient" not in obs:
            return accept
        # multiplicative hashing of the id: the fractions are spread evenly over [0, 1)
        fraction = (np.asarray(obs["patient"], np.int64) * 2654435761 % 2 ** 32) / 2 ** 32
        exploring = (fraction < self.explorers) & (np.asarray(obs["wait"]) >= self.explore_from)
        fresh_safe = ~np.asarray(obs["risky"]) & (np.asarray(obs["d"]) == 0)
        return accept & (~exploring | fresh_safe)

    def adapt_explorers(self, batch):
        """After a round (learners call it in update): explorers will start exploring at the
        median wait at which this type's patients got a kidney in this round, and their share
        shrinks by explorers_decay, towards 0."""
        if self.explorers == 0:
            return
        waits = []
        for inst, raw in batch:
            p = raw["patients"]
            mine = (inst.p_type == self.j) & (inst.p_arrival > self.warmup) & (p["status"] == TRANSPLANTED)
            waits.append(p["end"][mine] - inst.p_arrival[mine])
        waits = np.concatenate(waits)
        if len(waits) and not self.explorers_from_arrival:
            self.explore_from = float(np.median(waits))
        self.explorers *= self.explorers_decay

    def set_mode(self, mode):
        """'train' may explore, 'eval' does not."""
        self.mode = mode

    def state(self):
        """Current parameters, to check convergence and to save."""
        return {}
