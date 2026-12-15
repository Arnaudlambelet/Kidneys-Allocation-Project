"""Bandit agents (step 10b): one bandit per patient type, whose arms are threshold rules.

Arm X: accept a risky kidney iff wait < X (X = 0 never, X = inf always); safe kidneys are
always accepted. The same arms at level 1 (deterioration): an accepted offer is worth u * kappa(d),
and "wait for a fresh safe kidney after wait X" is exactly such an arm. (Ignacia's guide suggests
arms on d at level 1; not implemented.)
The type holds a probability over the arms. In train mode every patient plays one arm for
their whole stay, drawn from their id (decide stores nothing), plus:
  - a tiny fixed share of each type (bandit_never_share) always plays "never", so that every
    arm can be replayed each round;
  - the late explorers of Policy.explorers_decline (they follow their arm until their type's
    usual acceptance wait, then decline risky kidneys).
In eval mode the whole type plays the most likely arm.

Feedback after a round (settled patients only: arrived after the warm-up and at least `settle`
years before the horizon, not censored, as in metrics.py):
  - replay (full information, used by Hedge): under FCFS the offers a patient gets do not depend
    on her own declines, so along a patient's offers we can replay any rule at most as selective
    as the one she played (it accepts everything hers accepts, so it stops at or before her).
    Arm X is estimated only from patients who played a threshold <= X: arms are assigned at
    random, so they are a random sample (patients for whom X merely happens to be replayable
    would be a biased one).
  - bandit feedback (EXP3): only the utility of the patients who played the arm, importance
    weighted by the probability of playing it.
Update: every arm with an estimate moves by learning_rate * (its estimate - the
probability-weighted mean of the estimates); an arm without an estimate does not move, so it is
never pushed down just because nobody could evaluate it. Hedge plays the weights; EXP3 mixes a
uniform share bandit_exploration into them, which fades by explorers_decay per round (EXP3's own
exploration: it puts some patients on permissive arms, who accept risky kidneys early, which can
break a congestion, lesson 2; kept constant, it would make the regret grow linearly).
"""
import numpy as np
from .base import Policy
from ..offers import available_offers
from ..engine import WAITING
from ..setting import kappa


class ThresholdBandit(Policy):
    needs_offers = True

    def __init__(self, type_index, params, start="accept_all", settle=None, min_samples=20):
        self.j = type_index
        self.warmup, self.horizon = params.warmup, params.horizon
        self.settle = params.settle if settle is None else settle     # rewards from settled patients only
        self.nu, self.eta = params.patient_types[type_index].nu, params.eta
        self.arms = np.sort(np.array(params.bandit_arms, float))   # thresholds X, increasing
        self.algorithm = params.bandit_algorithm
        self.learning_rate = params.bandit_learning_rate
        self.exploration = params.bandit_exploration if self.algorithm == "exp3" else 0.0
        self.never_share = params.bandit_never_share
        self.set_explorers(params)
        self.min_samples = min_samples
        # start: 90% of the probability on "always" (accept_all) or on "never" (refuse_all)
        k = len(self.arms)
        self.log_weights = np.zeros(k)
        self.log_weights[k - 1 if start == "accept_all" else 0] = np.log(9 * (k - 1))
        self.mode = "train"
        # per round, for the report: probabilities played, replayed estimates, samples per arm
        self.history = {"played": [], "estimates": [], "samples": [], "standard_error": [],
                        "versus_never": [], "versus_never_error": []}

    # ------------------------------------------------------------------ who plays what

    def weights(self):
        """Probabilities of the arms (Hedge weights)."""
        w = np.exp(self.log_weights - self.log_weights.max())
        return w / w.sum()

    def played(self):
        """Probability that a patient of the type plays each arm in train mode."""
        p = (1 - self.exploration) * self.weights() + self.exploration / len(self.arms)
        p = (1 - self.never_share) * p
        p[0] += self.never_share
        return p

    def best_arm(self):
        return int(np.argmax(self.log_weights))

    def arm_of(self, patients):
        """Arm of each patient in train mode, from her id (a hash independent of the explorers')."""
        fraction = (np.asarray(patients, np.int64) * 2246822519 + 3266489917) % 2 ** 32 / 2 ** 32
        never = fraction < self.never_share
        u = (fraction - self.never_share) / (1 - self.never_share)
        p = (1 - self.exploration) * self.weights() + self.exploration / len(self.arms)
        arm = np.minimum(np.searchsorted(np.cumsum(p), u, side="right"), len(self.arms) - 1)
        return np.where(never, 0, arm)

    def decide(self, obs, rng):
        if self.mode == "train" and "patient" in obs:
            threshold = self.arms[self.arm_of(obs["patient"])]
        else:
            threshold = np.full(len(obs["wait"]), self.arms[self.best_arm()])
        accept = ~np.asarray(obs["risky"]) | (np.asarray(obs["wait"]) < threshold)
        return self.explorers_decline(accept, obs)

    # ------------------------------------------------------------------ learning

    def replay(self, batch):
        """For every settled patient of the type: the utility each arm would have given along
        her offers (NaN where it cannot be replayed), her arm, and her own utility.
        Returns (utilities [patients x arms], arm played, explorer?, own utility)."""
        out = {"utility": [], "arm": [], "explorer": [], "own": []}
        k = len(self.arms)
        for inst, raw in batch:
            p, o = raw["patients"], raw["offers"]
            settled = np.flatnonzero((inst.p_type == self.j) & (inst.p_arrival > self.warmup)
                                     & (inst.p_arrival < self.horizon - self.settle)
                                     & (p["status"] != WAITING))
            arm = self.arm_of(settled)
            # threshold actually played: explorers stop accepting risky kidneys at explore_from
            fraction = (settled.astype(np.int64) * 2654435761 % 2 ** 32) / 2 ** 32
            explorer = fraction < self.explorers
            played = np.where(explorer, np.minimum(self.arms[arm], self.explore_from), self.arms[arm])

            # this type's settled patients' offers, by patient then wait
            # batch mechanisms: drop the offers made after the winner in the same round
            available = available_offers(raw) if "position" in o else np.ones(len(o["patient"]), bool)
            rows = np.flatnonzero(np.isin(o["patient"], settled) & available)
            rows = rows[np.lexsort((o["wait"][rows], o["patient"][rows]))]
            patient, wait, risky = o["patient"][rows], o["wait"][rows], o["risky"][rows]
            value = np.where(risky, self.nu, 1.0) * kappa(o["d"][rows], self.eta)
            starts = np.flatnonzero(np.r_[True, patient[1:] != patient[:-1]]) if len(rows) else np.zeros(0, int)
            where = np.searchsorted(settled, patient[starts])          # row of each patient with offers

            utility = np.zeros((len(settled), k))     # no acceptable offer: she left, 0
            for a, threshold in enumerate(self.arms):
                if len(rows) == 0:
                    break
                index = np.where(~risky | (wait < threshold), np.arange(len(rows)), len(rows))
                first = np.minimum.reduceat(index, starts)
                got = first < len(rows)
                utility[where[got], a] = value[first[got]]
            # arm a is replayable only from patients who played a threshold <= arm a
            utility[played[:, None] > self.arms[None, :]] = np.nan
            out["utility"].append(utility)
            out["arm"].append(arm)
            out["explorer"].append(explorer)
            out["own"].append(p["utility"][settled])
        return [np.concatenate(out[f]) for f in ["utility", "arm", "explorer", "own"]]

    def estimates(self, batch):
        """Replayed mean utility and number of samples per arm; EXP3's bandit-feedback gains.
        Also records, for the report, the standard error of each replayed mean and the paired
        difference of each arm with "never" on the same trajectories (the patients who played
        "never" can be replayed for every arm), with its standard error."""
        utility, arm, explorer, own = self.replay(batch)
        samples = np.sum(~np.isnan(utility), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.history["standard_error"].append(np.nanstd(utility, axis=0, ddof=1) / np.sqrt(samples))
            both = ~np.isnan(utility[:, :1]) & ~np.isnan(utility)
            diff = np.where(both, utility - utility[:, :1], np.nan)
            n = both.sum(axis=0)
            self.history["versus_never"].append(np.nanmean(diff, axis=0))
            self.history["versus_never_error"].append(np.nanstd(diff, axis=0, ddof=1) / np.sqrt(n))
        with np.errstate(invalid="ignore"):
            replayed = np.where(samples >= self.min_samples, np.nansum(utility, axis=0) / np.maximum(samples, 1), np.nan)
        # bandit feedback: own utility of the patients who played the arm (explorers excluded),
        # weighted by 1 / probability of playing it
        players = ~explorer
        q = self.played()
        n = max(players.sum(), 1)
        counts = np.bincount(arm[players], minlength=len(self.arms))
        gains = np.bincount(arm[players], weights=own[players], minlength=len(self.arms)) / (n * q)
        gains = np.where(counts >= self.min_samples, gains, np.nan)
        return replayed, samples, gains

    def apply_gains(self, gains):
        """Move the arms with an estimate relative to the probability-weighted mean of the
        estimates; arms without an estimate (NaN) keep their weight relative to that mean."""
        known = ~np.isnan(gains)
        if not known.any():
            return
        p = self.weights()
        mean = np.sum(p[known] * gains[known]) / p[known].sum()
        self.log_weights[known] += self.learning_rate * (gains[known] - mean)

    def update(self, batch):
        replayed, samples, gains = self.estimates(batch)
        self.history["played"].append(self.played())
        self.history["estimates"].append(replayed)
        self.history["samples"].append(samples)
        self.apply_gains(replayed if self.algorithm == "hedge" else gains)
        self.adapt_explorers(batch)
        self.exploration *= self.explorers_decay    # exp3's uniform share fades like the explorers

    # ------------------------------------------------------------------ reporting

    def regret(self):
        """Cumulative regret after each round: utility lost against the best fixed arm in
        hindsight, both measured with the replayed estimates of every round (the environment
        that actually happened)."""
        est = np.array(self.history["estimates"])
        played = np.array(self.history["played"])
        known = ~np.isnan(est).any(axis=0)             # arms estimated in every round
        if len(est) == 0 or not known.any():
            return np.zeros(0)
        e = est[:, known]
        own = np.sum(played[:, known] * e, axis=1) / played[:, known].sum(axis=1)
        return np.max(np.cumsum(e, axis=0), axis=1) - np.cumsum(own)

    def average_strategy(self):
        """Time-averaged probability of each arm over the rounds played."""
        return np.mean(self.history["played"], axis=0) if self.history["played"] else self.played()

    def state(self):
        return {"probabilities": self.weights(), "best_arm": self.best_arm()}

    def changed(self, old_state, tol=0.02):
        return (old_state["best_arm"] != self.best_arm()
                or bool(np.max(np.abs(self.weights() - old_state["probabilities"])) > tol))
