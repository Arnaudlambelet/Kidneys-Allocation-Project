"""Policy gradient (REINFORCE): learn the decision directly, not a value.

The other learners estimate what waiting is worth and accept when the kidney is worth more.
Here the decision rule itself has parameters, moved in the direction that raises the
patients' final utility. A different family of RL methods (policy-based vs value-based).

Rule: accept iff u * kappa(d) >= b(wait), with u = 1 (safe) or nu (risky) as everywhere else,
and b(wait) = theta_0 + sum_k theta_k phi_k(wait) a learned threshold: Gaussian bumps phi_k
centred between 0 and 3 years (beyond, only theta_0 remains). b plays the role of V(wait)
in the other learners, so threshold() / state() are inherited.

Exploration: the policy is random in training, in one of two ways.
  - exploration="patient" (default; PGPE, Sehnke et al. 2010, the idea of evolution
    strategies): each patient draws theta_i = theta + sigma * epsilon_i once (epsilon_i ~
    N(0, I), from their id, new each round, antithetic pairs) and keeps it while on the list.
    REINFORCE on that distribution: grad log N(theta_i) = epsilon_i / sigma, so
        loss = - mean over patients of (G_i - mean G) * log N(theta_i | theta, sigma^2)
    with G_i the patient's final utility (patients table; censored patients dropped).
    sigma goes from 0.2 to 0.02 over 30 rounds.
  - exploration="offer" (the textbook version): every decision is drawn,
    P(accept) = sigmoid((u kappa(d) - b(wait)) / tau), tau from 0.1 to 0.01; REINFORCE over
    the offers a patient really had, loss = - mean log pi(decision) (G - baseline(wait)),
    baseline = mean final utility of this type's patients still waiting at that wait.
Why "patient" by default (measured, fixed world, see CLAUDE.md 5.9): drawn offer by offer,
a patient who declines at 1 year almost surely accepts one of the ~90 risky kidneys that
follow before the safe one comes, so under the random policy waiting IS worth less than
accepting, and REINFORCE rightly learns "accept everything". A decision that matters is a
whole sequence of declines: the randomness must be consistent along a patient's stay.

In evaluation: the deterministic rule with theta. Gradient by PyTorch's autodiff, Adam.

Limit (measured): from "accept everything" (b = 0) no perturbation changes a decision
(risky kidneys are worth 0.4 or 0.6, far above b), so the gradient is pure noise and theta
stays put. Start from "selective" (b = 0.8), near the decision boundary.
"""
import numpy as np
import torch
from .threshold import LearnedThreshold
from ..engine import WAITING
from ..offers import available_offers, offer_values
from ..setting import kappa


def gaussian_basis(wait, centers, width):
    """Columns: 1, then one Gaussian bump per center."""
    wait = np.asarray(wait, float)[:, None]
    return np.column_stack([np.ones(len(wait)), np.exp(-0.5 * ((wait - centers) / width) ** 2)])


def waiting_value(batch, type_index, warmup, bins, min_patients=20):
    """Mean final utility of the patients of this type still on the list after each wait in
    `bins` (censored excluded). Bins with too few patients take the last reliable value."""
    stay, utility = [], []
    for inst, raw in batch:
        p = raw["patients"]
        mine = (inst.p_type == type_index) & (inst.p_arrival > warmup) & (p["status"] != WAITING)
        stay.append(p["end"][mine] - inst.p_arrival[mine])
        utility.append(p["utility"][mine])
    stay, utility = np.concatenate(stay), np.concatenate(utility)
    if len(stay) == 0:
        return np.zeros(len(bins))
    order = np.argsort(stay)
    stay, utility = stay[order], utility[order]
    tail_sum = np.cumsum(utility[::-1])[::-1]
    first = np.searchsorted(stay, bins, side="right")
    n_left = len(stay) - first
    seen = n_left >= min_patients
    if not seen.any():
        return np.full(len(bins), utility.mean())
    out = tail_sum[np.minimum(first, len(stay) - 1)] / np.maximum(n_left, 1)
    last = np.flatnonzero(seen)[-1]
    out[last + 1:] = out[last]
    return out


class PolicyGradient(LearnedThreshold):
    def __init__(self, type_index, params, start="accept_all", exploration="patient",
                 n_basis=6, max_basis_wait=3.0, tau_start=0.1, tau_end=0.01,
                 sigma_start=0.2, sigma_end=0.02, anneal_rounds=30, lr=0.02, steps=20,
                 patient_steps=1, max_offers=200000, **kw):
        super().__init__(type_index, params, start=start, **kw)
        self.params = params
        self.exploration = exploration
        self.needs_offers = exploration == "offer"     # the patient version reads G only
        self.sigma_start, self.sigma_end = sigma_start, sigma_end
        self.noise_table = None
        self.centers = np.linspace(0, max_basis_wait, n_basis)
        self.width = self.centers[1] - self.centers[0]
        # starting threshold: 0 accepts everything; 0.8 refuses risky kidneys (nu <= 0.6)
        # and accepts fresh safe ones
        theta = np.zeros(n_basis + 1)
        theta[0] = 0.0 if start == "accept_all" else 0.8
        self.theta = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        self.opt = torch.optim.Adam([self.theta], lr=lr)
        self.tau_start, self.tau_end, self.anneal_rounds = tau_start, tau_end, anneal_rounds
        self.steps, self.patient_steps, self.max_offers = steps, patient_steps, max_offers
        self.round = 0
        self.rng = np.random.default_rng(700 + type_index)   # subsampling only
        self.V = self.b(self.bins)

    def anneal(self, start, end):
        """Geometric schedule from `start` (round 0) to `end` (round anneal_rounds - 1)."""
        frac = min(self.round / max(self.anneal_rounds - 1, 1), 1.0)
        return start * (end / start) ** frac

    @property
    def tau(self):
        return self.anneal(self.tau_start, self.tau_end)

    @property
    def sigma(self):
        return self.anneal(self.sigma_start, self.sigma_end)

    def patient_noise(self, patients):
        """epsilon_i ~ N(0, I), one vector per patient id, fixed during a round and drawn
        again each round. Antithetic: patients 2k and 2k+1 get opposite vectors (variance)."""
        n = int(np.max(patients)) + 2 if len(patients) else 2
        if self.noise_table is None or len(self.noise_table) < n:
            n = max(n, int(1.5 * self.params.lambda_p * self.params.horizon) + 2)
            rng = np.random.default_rng([900 + self.j, self.round])
            half = rng.standard_normal(((n + 1) // 2, len(self.centers) + 1))
            self.noise_table = np.empty((2 * len(half), half.shape[1]))
            self.noise_table[0::2], self.noise_table[1::2] = half, -half
        return self.noise_table[np.asarray(patients)]

    def b(self, wait):
        """The learned threshold b(wait)."""
        return gaussian_basis(wait, self.centers, self.width) @ self.theta.detach().numpy()

    def prob_accept(self, wait, value):
        return 1.0 / (1.0 + np.exp(-(np.asarray(value) - self.b(wait)) / self.tau))

    def decide(self, obs, rng):
        u = np.where(obs["risky"], obs["nu"], 1.0)
        value = u * kappa(obs["d"], self.eta)
        if self.noise > 0:
            value = value + self.noise * rng.standard_normal(len(value))
        if self.mode == "train" and self.exploration == "offer":
            return rng.random(len(value)) < self.prob_accept(obs["wait"], value)
        if self.mode == "train" and "patient" in obs:     # each patient has their own theta_i
            phi = gaussian_basis(obs["wait"], self.centers, self.width)
            theta_i = self.theta.detach().numpy() + self.sigma * self.patient_noise(obs["patient"])
            return value >= np.sum(phi * theta_i, axis=1)
        return value >= self.b(obs["wait"])

    def gradient_step(self, wait, value, accepted, advantage):
        """One Adam step on - mean log pi(decision) * advantage. Returns the loss."""
        phi = torch.tensor(gaussian_basis(wait, self.centers, self.width))
        z = (torch.tensor(np.asarray(value, float)) - phi @ self.theta) / self.tau
        a = torch.tensor(np.asarray(accepted, float))
        log_pi = a * torch.nn.functional.logsigmoid(z) + (1 - a) * torch.nn.functional.logsigmoid(-z)
        loss = -(log_pi * torch.tensor(np.asarray(advantage, float))).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss)

    def changed(self, old_state, tol=0.01):
        """Still learning while b moves by more than `tol` on average (as qlearning.py): at
        level 0 the threshold alone can stay put while b changes."""
        return (old_state["threshold"] != self.threshold()
                or bool(np.mean(np.abs(self.V - old_state["V"])) > tol))

    def update(self, batch):
        if self.exploration == "patient":
            self.update_patient(batch)
        else:
            self.update_offer(batch)
        self.round += 1
        self.noise_table = None                            # new perturbations next round
        self.V = self.b(self.bins)

    def update_patient(self, batch):
        """REINFORCE on the per-patient parameters theta_i ~ N(theta, sigma^2 I):
        grad log N(theta_i) = epsilon_i / sigma, so the loss is
            - mean over patients of (G_i - mean G) * log N(theta_i | theta, sigma^2 I)."""
        G, eps = [], []
        for inst, raw in batch:
            p = raw["patients"]
            mine = np.flatnonzero((inst.p_type == self.j) & (inst.p_arrival > self.warmup)
                                  & (p["status"] != WAITING))       # censored: dropped
            G.append(p["utility"][mine])
            eps.append(self.patient_noise(mine))
        G, eps = np.concatenate(G), np.concatenate(eps)
        if len(G) < 20:                                   # too little data: keep theta
            return
        sigma = self.sigma
        theta_i = torch.tensor(self.theta.detach().numpy() + sigma * eps)   # fixed samples
        advantage = torch.tensor(G - G.mean())
        for _ in range(self.patient_steps):
            log_density = -((theta_i - self.theta) ** 2).sum(axis=1) / (2 * sigma ** 2)
            loss = -(advantage * log_density).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def update_offer(self, batch):
        """REINFORCE on the decisions, drawn offer by offer (exploration='offer')."""
        base = waiting_value(batch, self.j, self.warmup, self.bins)
        parts = []
        for inst, raw in batch:
            o = available_offers(raw, self.params, self.j)
            status = raw["patients"]["status"][o["patient"]]
            keep = status != WAITING                       # censored: final utility unknown
            o = {f: v[keep] for f, v in o.items()}
            o["G"] = raw["patients"]["utility"][o["patient"]]
            o["value"] = offer_values(o, self.params.eta)
            parts.append(o)
        o = {f: np.concatenate([q[f] for q in parts]) for f in parts[0]}
        n = len(o["wait"])
        if n >= 20:                                        # too little data: keep theta
            if n > self.max_offers:
                keep = self.rng.choice(n, self.max_offers, replace=False)
                o = {f: v[keep] for f, v in o.items()}
            b = np.minimum((o["wait"] / self.bin_width).astype(int), len(self.bins) - 1)
            advantage = o["G"] - base[b]
            for _ in range(self.steps):
                self.gradient_step(o["wait"], o["value"], o["accepted"], advantage)
