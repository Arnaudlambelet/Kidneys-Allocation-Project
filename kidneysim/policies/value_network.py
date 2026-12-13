"""Value network: QLearning's value of declining, W, learned by a small neural network (PyTorch).

Decision, as in QLearning: accept iff u * kappa(d) >= W(features), u = 1 (safe) or nu (risky).
W is an afterstate value: the patient's situation after declining, whatever kidney was declined.
So its features describe the patient, never the offer (no d, no organ): here the wait, delta and
nu, and with compatibility on the blood group (one-hot) and the cPRA (obs fields put by the
engine). A new patient feature (a Pi declaration, ...) is one function in FEATURES.

Targets: exactly QLearning's (Watkins's Q(lambda = 1) along each patient's actual offers, one
sample per wait bin started while waiting; see qlearning.py), with W read from the network
instead of a table. Update: the network is warm-started and fitted (squared error, so it
learns the mean target) to damped targets (1 - step) * W_old + step * target, the same fixed
point and step as the tabular learners. Wait bins with fewer than min_visits samples are not
used, and the wait is capped at the longest well-observed bin: beyond it W stays flat (lesson 3).
W is clipped to [0, 1] (deviation from a plain network, which the tables never need: their W is a
mean of utilities in [0, 1]). Unclipped, the first level-1 run had W = 1.006 for healthy patients
at long waits: they refused even fresh safe kidneys and the list collapsed (welfare 0).

One network per type (default), or one network shared by several types (pass the same
ValueModel to each; the registry builds it): then delta and nu tell the types apart, and the
network can generalise across types. A shared model is fitted once per round, when every
type using it has handed in its samples. Its W moves more from round to round (one fit serves
all types), so the registry stops it at a looser tolerance (tol = 0.02 instead of 0.01).

Hyperparameters are constructor defaults for now (config.py is not ours to change in this
session); they move to YAML once agreed. decide() runs the network in numpy: it is called once
per kidney and torch's per-call overhead would dominate.
"""
import numpy as np
import torch
from .base import Policy
from ..setting import kappa
from ..engine import EXITED
from ..offers import available_offers
from ..compatibility import BLOOD_GROUPS, is_on, type_fields

# feature name -> column, from an obs-like dict (wait, nu, patient_type; with compatibility on,
# blood_group and cpra) and delta of each type
FEATURES = {
    "wait": lambda obs, delta: np.asarray(obs["wait"], float),
    "delta": lambda obs, delta: delta[np.asarray(obs["patient_type"])],
    "nu": lambda obs, delta: np.asarray(obs["nu"], float),
    "cpra": lambda obs, delta: np.asarray(obs["cpra"], float),
    **{f"blood_{g}": (lambda obs, delta, k=k: (np.asarray(obs["blood_group"]) == k).astype(float))
       for k, g in enumerate(BLOOD_GROUPS)},
}
PATIENT_FIELDS = ["nu", "blood_group", "cpra"]     # per-patient obs fields the features may read


def default_features(params):
    """wait, delta and nu; with compatibility on, also the blood group (one-hot) and the cPRA."""
    extra = [f"blood_{g}" for g in BLOOD_GROUPS] + ["cpra"] if is_on(params) else []
    return tuple(["wait", "delta", "nu"] + extra)


class ValueModel:
    """A small MLP W(features), shared by the policies that joined it. Fitted once per round,
    when every member has added its samples."""

    def __init__(self, n_inputs, start_value, hidden=(32, 32), step=0.5, epochs=4, batch_size=1024,
                 lr=3e-3, seed=0):
        torch.manual_seed(seed)
        layers, width = [], n_inputs
        for h in hidden:
            layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
            width = h
        last = torch.nn.Linear(width, 1)
        with torch.no_grad():          # start constant: W = 0 accepts everything, W = 1 refuses risky
            last.weight.zero_()
            last.bias.fill_(start_value)
        self.net = torch.nn.Sequential(*layers, last)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.generator = torch.Generator().manual_seed(seed)
        self.step, self.epochs, self.batch_size = step, epochs, batch_size
        self.center, self.scale = np.zeros(n_inputs), np.ones(n_inputs)   # fixed at the first fit
        self.fitted = False
        self.members, self.pending = 0, []
        self.copy_weights()

    def join(self):
        self.members += 1

    def copy_weights(self):
        """numpy copies of the weights, for predict()."""
        self.weights = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                        for m in self.net if isinstance(m, torch.nn.Linear)]

    def predict(self, X):
        """W for each row of X (numpy forward pass), clipped to [0, 1]: W is a mean of utilities,
        which lie in [0, 1]. Unclipped, a W slightly above 1 at long waits (healthy, level 1)
        refuses even fresh safe kidneys; those patients then decline every kidney at the head of
        the list, every kidney deteriorates, and the list collapses (welfare 0 in a test run)."""
        h = (np.asarray(X, float) - self.center) / self.scale
        for i, (w, b) in enumerate(self.weights):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        return np.clip(h[:, 0], 0.0, 1.0)

    def add(self, X, target):
        """A member's samples of this round; the last member to hand them in triggers the fit."""
        self.pending.append((X, target))
        if len(self.pending) == self.members:
            X = np.concatenate([x for x, _ in self.pending])
            target = np.concatenate([t for _, t in self.pending])
            self.pending = []
            if len(X):
                self.fit(X, target)

    def fit(self, X, target):
        """Move W halfway (step) towards the targets: fit the damped targets, warm start."""
        if not self.fitted:       # standardise with the first round's data, then keep it fixed
            self.center, std = X.mean(axis=0), X.std(axis=0)
            self.scale = np.where(std > 1e-9, std, 1.0)       # a constant feature stays harmless
            self.fitted = True
        damped = (1 - self.step) * self.predict(X) + self.step * target
        inputs = torch.tensor((X - self.center) / self.scale, dtype=torch.float32)
        y = torch.tensor(damped, dtype=torch.float32)
        for _ in range(self.epochs):
            order = torch.randperm(len(y), generator=self.generator)
            for start in range(0, len(y), self.batch_size):
                rows = order[start:start + self.batch_size]
                self.optimizer.zero_grad()
                loss = torch.mean((self.net(inputs[rows])[:, 0] - y[rows]) ** 2)
                loss.backward()
                self.optimizer.step()
        self.copy_weights()


class ValueNetwork(Policy):
    needs_offers = True

    def __init__(self, type_index, params, start="accept_all", features=None,
                 model=None, bin_width=0.05, max_wait=15.0, min_visits=20, tol=0.01, **model_options):
        self.j = type_index
        self.warmup, self.eta = params.warmup, params.eta
        self.set_explorers(params)                      # training only, see Policy
        self.decision_noise = params.decision_noise
        self.nu = params.patient_types[type_index].nu
        self.delta = np.array([t.delta for t in params.patient_types])
        self.features = list(features or default_features(params))
        self.typical = type_fields(params, type_index, 1)   # blood group and cPRA of a typical patient
        self.bin_width, self.min_visits = bin_width, min_visits
        self.tol = tol                                   # stopping tolerance on W, see changed()
        self.bins = np.arange(0, max_wait, bin_width)
        self.wait_cap = np.inf                           # longest well-observed wait (set by update)
        self.model = model or ValueModel(len(self.features), 0.0 if start == "accept_all" else 1.0,
                                         seed=type_index, **model_options)
        self.model.join()
        self.mode = "train"

    def inputs(self, obs):
        """Feature matrix of an obs-like dict, the wait capped at the longest well-observed one."""
        obs = dict(obs, wait=np.minimum(np.asarray(obs["wait"], float), self.wait_cap))
        return np.column_stack([FEATURES[f](obs, self.delta) for f in self.features])

    def W(self, obs):
        """Value of declining (= of continuing to wait) for each row of obs."""
        return self.model.predict(self.inputs(obs))

    def offer_value(self, risky, nu, d):
        return np.where(risky, nu, 1.0) * kappa(d, self.eta)

    def decide(self, obs, rng):
        accept = self.accepts(self.offer_value(obs["risky"], obs["nu"], obs["d"]), self.W(obs), rng)
        return self.explorers_decline(accept, obs)

    def samples(self, batch):
        """(wait bin, obs at the start of the bin, target) of every sample of the round:
        QLearning.samples with W(features) in place of the table (see qlearning.py)."""
        bins_out, fields, targets = [], [], []
        for inst, raw in batch:
            o, p = raw["offers"], raw["patients"]
            mine = np.flatnonzero((inst.p_type == self.j) & (inst.p_arrival > self.warmup))
            if len(mine) == 0:
                continue
            # this type's offers, sorted by patient then wait; in a batch round, offers made after
            # the winner were never really available (offers.available_offers), as in QLearning
            available = available_offers(raw) if "position" in o else np.ones(len(o["patient"]), bool)
            rows = np.flatnonzero(np.isin(o["patient"], mine) & available)
            rows = rows[np.lexsort((o["wait"][rows], o["patient"][rows]))]
            pat, wait = o["patient"][rows], o["wait"][rows]
            x = self.offer_value(o["risky"][rows], o["nu"][rows], o["d"][rows])
            w_here = self.W({"wait": wait, "patient_type": o["patient_type"][rows],
                             **{f: o[f][rows] for f in PATIENT_FIELDS if f in o}})
            greedy = x >= w_here                                # would the greedy rule accept?
            actual = o["accepted"][rows]
            last = np.r_[pat[1:] != pat[:-1], True]             # last offer of each patient
            # stop at a greedy accept (x), at an actual accept the greedy rule declines
            # (bootstrap W), or after the last offer (nan: decided by the patient's fate)
            stop = greedy | actual | last
            value = np.where(greedy, x, np.where(actual, w_here, np.nan))
            idx = np.where(stop, np.arange(len(rows)), len(rows))
            first_stop = np.minimum.accumulate(idx[::-1])[::-1]   # next stop at or after i

            # samples: patient i still waiting at the start of bins 0 .. n_i - 1
            stay = p["end"][mine] - inst.p_arrival[mine]
            n = np.minimum(np.ceil(stay / self.bin_width).astype(int), len(self.bins))
            pid = np.repeat(mine, n)
            b = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            # first offer at or after the start of the bin (offers sorted by patient, wait)
            start = np.searchsorted(pat * 1e3 + wait, pid * 1e3 + self.bins[b])
            if len(rows):
                k = np.minimum(start, len(rows) - 1)
                has_offer = (start < len(rows)) & (pat[k] == pid)
                target = np.where(has_offer, value[first_stop[k]], np.nan)
            else:
                target = np.full(len(pid), np.nan)
            # no greedy stop in the data: the patient declined everything from then on
            fate_known = p["status"][pid] == EXITED          # left the list -> 0; censored -> drop
            target = np.where(np.isnan(target) & fate_known, 0.0, target)
            ok = ~np.isnan(target)
            bins_out.append(b[ok])
            per_patient = {"nu": inst.p_nu, "blood_group": getattr(inst, "p_blood", None),
                           "cpra": getattr(inst, "p_cpra", None)}     # hand-made instances: nu only
            fields.append({f: v[pid][ok] for f, v in per_patient.items() if v is not None})
            targets.append(target[ok])
        if not bins_out:
            empty = {"nu": np.zeros(0), "blood_group": np.zeros(0, int), "cpra": np.zeros(0)}
            return np.zeros(0, int), self.sample_obs(np.zeros(0, int), empty), np.zeros(0)
        b = np.concatenate(bins_out)
        merged = {f: np.concatenate([x[f] for x in fields]) for f in fields[0]}
        return b, self.sample_obs(b, merged), np.concatenate(targets)

    def sample_obs(self, b, patient):
        """The patient's situation at the start of wait bin b (patient: her nu, blood group, cPRA)."""
        return {"wait": self.bins[b], "patient_type": np.full(len(b), self.j), **patient}

    def update(self, batch):
        b, obs, target = self.samples(batch)           # targets with this round's explorers
        self.adapt_explorers(batch)
        n = np.bincount(b, minlength=len(self.bins))
        ok = n >= self.min_visits
        keep = ok[b]
        if ok.any():
            # beyond the longest well-observed wait, W stays flat (lesson 3)
            self.wait_cap = self.bins[np.flatnonzero(ok)[-1]]
        X = self.inputs({f: v[keep] for f, v in obs.items()})
        self.model.add(X, target[keep])                # a shared model fits once all types are in

    def grid_W(self):
        """W in the middle of every wait bin, for this type's nu."""
        mid = self.bins + self.bin_width / 2
        typical = {f: np.repeat(v, len(mid)) for f, v in self.typical.items()}
        return self.W({"wait": mid, "nu": np.full(len(mid), self.nu), "patient_type": np.full(len(mid), self.j),
                       **typical})

    def accepts_risky(self):
        """Greedy decision on a risky kidney (d = 0) in every wait bin."""
        return self.nu >= self.grid_W()

    def state(self):
        W = self.grid_W()
        return {"W": W, "accepts_risky": self.nu >= W}

    def changed(self, old_state):
        """As QLearning: the risky decisions changed, or (with deterioration) W still moves by
        more than self.tol on average over the waits."""
        if not np.array_equal(old_state["accepts_risky"], self.accepts_risky()):
            return True
        if self.eta == 0:
            return False
        return bool(np.mean(np.abs(self.grid_W() - old_state["W"])) > self.tol)


def shared_value_network(start):
    """Registry factory: one network shared by all the types that use this policy, with delta
    and nu as inputs (and blood group and cPRA with compatibility on). make_policies builds the
    types in order, so a new model starts whenever the type index does not increase (a new
    make_policies call)."""
    def make(j, params):
        features = default_features(params)
        if make.model is None or j <= make.last:
            make.model = ValueModel(len(features), 0.0 if start == "accept_all" else 1.0, seed=0)
        make.last = j
        return ValueNetwork(j, params, start=start, features=features, model=make.model, tol=0.02)
    make.model, make.last = None, -1
    return make
