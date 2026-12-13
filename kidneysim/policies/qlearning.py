"""Tabular Q-learning, one table per patient type. Step 9.

An offer is (organ, d) to a patient who has waited `wait`. Accepting ends the patient's
time on the list with a known reward x = u * kappa(d) (u = 1 safe, nu risky), so
Q(accept) needs no learning. Declining leads to the same situation whatever kidney was
declined: the patient simply keeps waiting. So Q(decline) depends only on the patient's
own state after the decision (the "afterstate"), here the wait bin:
    Q(offer, decline) = W(wait)          decide: accept iff u * kappa(d) >= W(wait)
Later, mechanism state seen through view() (e.g. a penalty after a decline) would be
added to the afterstate.

Samples. A patient still waiting at the start of wait bin b is in afterstate b, whether or
not they just declined something. So every patient (of the type, arrived after the
warm-up) gives one sample per wait bin they start while waiting. Its target follows the
greedy rule (current W) along the patient's actual offers from then on:
  - the first offer the greedy rule accepts                      -> target x of that offer
  - the patient actually accepted an offer the greedy rule declines -> target W(its wait)
    (the data stops there: bootstrap, as in Q-learning)
  - no such offer and the patient left the list                  -> target 0
  - no such offer and the patient is still waiting at the horizon -> dropped (censored)
This is Watkins's Q(lambda) with lambda = 1. It is valid because the offers a patient
receives do not depend on their own past declines (FCFS), and it avoids a problem of
one-step targets here: offers come every few days, so a one-step target nearly always
points back into the same wait bin and the values would creep for hundreds of rounds.

Update: each round, every bin with at least min_visits samples moves halfway to the mean
of its targets (step 0.5). This deviates from alpha = 1/visits on purpose: the environment
changes while the patients learn, and 1/visits would lock W onto the first rounds.
Wait bins beyond the last one observed this round move towards its value (lesson 3),
as in LearnedThreshold.

Exploration. Every waiting patient gives samples for every bin, so W is learned at all
waits that patients of the type reach. Waits they never reach stay unknown: at level 1 the
unhealthy accept the first deteriorated risky kidney and never see that a fresh safe kidney
comes later. Explorers (params.explorers, see Policy.explorers_decline) fix that: a share of
the patients follow the rule until the usual acceptance wait, then accept only fresh safe
kidneys, and their offers show the greedy rule what waiting brings. Without exploration, the greedy rule is the behaviour, so the target is the
patient's final utility and W equals LearnedThreshold's V exactly. Random accepts would
break the congestion (lesson 2); the option explore > 0 only declines at random.
Arnaud's exploration: params.random_declines (p0) sets explore and random_declines_decay its decay, so
every patient declines an offer at random with probability p0 * decay^round. The explorers' and the
random decliners' trajectories are samples like any other (every patient of the type is used).

qlearning_target = "best_response" selects Arnaud's Q-learning instead (qlearning_best_response.py).
"""
import numpy as np
from .base import Policy
from ..offers import available_offers
from ..setting import kappa
from ..engine import EXITED


class QLearning(Policy):
    needs_offers = True

    def __init__(self, type_index, params, start="accept_all", bin_width=0.05, max_wait=15.0,
                 explore=None, explore_decay=None, step=0.5, min_visits=20):
        self.j = type_index
        self.warmup = params.warmup
        self.eta = params.eta
        self.set_explorers(params)                      # training only, see Policy
        self.decision_noise = params.decision_noise
        self.nu = params.patient_types[type_index].nu
        self.bin_width = bin_width
        self.bins = np.arange(0, max_wait, bin_width)
        # W = Q(decline) per wait bin. Start 0 accepts everything; start 1 refuses every
        # risky kidney (and still accepts safe ones: 1 >= 1)
        self.W = np.full(len(self.bins), 0.0 if start == "accept_all" else 1.0)
        self.explore = params.random_declines if explore is None else explore
        self.explore_decay = params.random_declines_decay if explore_decay is None else explore_decay
        self.step, self.min_visits = step, min_visits
        self.round = 0
        self.mode = "train"

    def wait_bin(self, wait):
        return np.minimum((np.asarray(wait) / self.bin_width).astype(int), len(self.bins) - 1)

    def offer_value(self, risky, nu, d):
        return np.where(risky, nu, 1.0) * kappa(d, self.eta)

    def decide(self, obs, rng):
        accept = self.accepts(self.offer_value(obs["risky"], obs["nu"], obs["d"]),
                              self.W[self.wait_bin(obs["wait"])], rng)
        if self.mode == "train" and self.explore > 0:
            eps = self.explore * self.explore_decay ** self.round
            accept = accept & ~(rng.random(len(accept)) < eps)   # random declines only
        return self.explorers_decline(accept, obs)

    def samples(self, batch):
        """(wait bin, target) of every sample of the round, see the module docstring."""
        bins_out, targets = [], []
        for inst, raw in batch:
            o, p = raw["offers"], raw["patients"]
            mine = np.flatnonzero((inst.p_type == self.j) & (inst.p_arrival > self.warmup))
            if len(mine) == 0:
                continue

            # this type's offers, sorted by patient then wait
            # batch mechanisms: drop the offers made after the winner in the same round
            available = available_offers(raw) if "position" in o else np.ones(len(o["patient"]), bool)
            rows = np.flatnonzero(np.isin(o["patient"], mine) & available)
            rows = rows[np.lexsort((o["wait"][rows], o["patient"][rows]))]
            pat, wait = o["patient"][rows], o["wait"][rows]
            x = self.offer_value(o["risky"][rows], o["nu"][rows], o["d"][rows])
            greedy = x >= self.W[self.wait_bin(wait)]          # would the greedy rule accept?
            actual = o["accepted"][rows]
            last = np.r_[pat[1:] != pat[:-1], True]             # last offer of each patient
            # value at offer i if the patient follows the greedy rule from there on:
            # stop at a greedy accept (x), at an actual accept the greedy rule declines
            # (bootstrap W), or after the last offer (nan: decided by the patient's fate)
            stop = greedy | actual | last
            value = np.where(greedy, x, np.where(actual, self.W[self.wait_bin(wait)], np.nan))
            idx = np.where(stop, np.arange(len(rows)), len(rows))
            first_stop = np.minimum.accumulate(idx[::-1])[::-1]   # next stop at or after i

            # samples: patient i still waiting at the start of bins 0 .. n_i - 1
            stay = p["end"][mine] - inst.p_arrival[mine]
            n = np.minimum(np.ceil(stay / self.bin_width).astype(int), len(self.bins))
            pid = np.repeat(mine, n)
            b = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            # first offer at or after the start of the bin (offers sorted by patient, wait)
            start = np.searchsorted(pat * 1e3 + wait, pid * 1e3 + self.bins[b])
            k = np.minimum(start, len(rows) - 1) if len(rows) else np.zeros(len(pid), int)
            has_offer = (start < len(rows)) & (pat[k] == pid) if len(rows) else np.zeros(len(pid), bool)
            s = first_stop[k] if len(rows) else k
            target = np.where(has_offer, value[s] if len(rows) else np.nan, np.nan)
            # no greedy stop in the data: the patient declined everything from then on
            fate_known = p["status"][pid] == EXITED          # left the list -> 0; censored -> drop
            target = np.where(np.isnan(target) & fate_known, 0.0, target)
            ok = ~np.isnan(target)
            bins_out.append(b[ok])
            targets.append(target[ok])
        if not bins_out:
            return np.zeros(0, int), np.zeros(0)
        return np.concatenate(bins_out), np.concatenate(targets)

    def update(self, batch):
        b, target = self.samples(batch)                # targets with this round's explorers
        self.adapt_explorers(batch)
        n = np.bincount(b, minlength=len(self.bins))
        mean = np.bincount(b, weights=target, minlength=len(self.bins)) / np.maximum(n, 1)
        ok = n >= self.min_visits
        self.round += 1
        if not ok.any():
            return                                     # too little data: keep the old W
        # waits nobody reached this round: same target as the longest wait seen (lesson 3)
        last = np.flatnonzero(ok)[-1]
        mean[last + 1:] = mean[last]
        ok[last + 1:] = True
        self.W[ok] = (1 - self.step) * self.W[ok] + self.step * mean[ok]

    def accepts_risky(self):
        """Greedy decision on a risky kidney (d = 0) in every wait bin."""
        return self.nu >= self.W

    def state(self):
        return {"W": self.W.copy(), "accepts_risky": self.accepts_risky()}

    def changed(self, old_state, tol=0.01):
        """Did the decisions change? At level 0 only accepts_risky() matters. With deterioration
        the most declined kidney still accepted moves with W while accepts_risky() can stay the
        same, so we also say "changed" while W moves by more than `tol` on average over the
        waits (as LearnedThreshold does with V)."""
        if not np.array_equal(old_state["accepts_risky"], self.accepts_risky()):
            return True
        if self.eta == 0:
            return False
        return bool(np.mean(np.abs(self.W - old_state["W"])) > tol)

