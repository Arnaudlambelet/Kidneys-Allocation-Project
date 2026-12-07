"""Reading the offers table for learning: which offers a patient really had, what each
was worth, and how long patients spent at each waiting time.

Used by Bellman (model-based) and Q-learning (model-free). Both read only the outputs of
a simulation (patients, kidneys, offers), never the instance's hidden draws (exit times):
that would be data leakage (simulation guide, Section 6).
"""
import numpy as np
from .setting import kappa


def available_offers(raw, params, type_index=None, after=None):
    """Offers that patients of this type (None = every type) could really have taken, after
    time `after` (default: the warm-up). Returns a dict of arrays: patient, patient_type,
    time, wait, d, risky, nu, accepted, position.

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
    fields = ("patient", "patient_type", "time", "wait", "d", "risky", "nu", "accepted", "position")
    return {f: o[f][keep] for f in fields}


def offer_values(offers, eta, nu=None):
    """u * kappa(d): u = 1 for a safe kidney, nu for a risky one (the patient's own nu, or
    the `nu` given, to value other patients' offers for this type)."""
    u = np.where(offers["risky"], offers["nu"] if nu is None else nu, 1.0)
    return u * kappa(offers["d"], eta)


def exposure(inst, raw, params, type_index, edges, after=None):
    """Patient-years that patients of this type (None = every type) spent at each waiting time, per bin
    [edges[b], edges[b+1]), counted after time `after` (default: the warm-up).
    A patient waits from arrival to `end` (transplant, exit, or the horizon if censored)."""
    after = params.warmup if after is None else after
    mine = np.ones(len(inst.p_type), bool) if type_index is None else inst.p_type == type_index
    arrival, end = inst.p_arrival[mine], raw["patients"]["end"][mine]
    w0 = np.maximum(after - arrival, 0.0)          # wait when we start counting
    w1 = end - arrival                             # wait when the patient leaves the list
    ok = w1 > w0
    w0, w1 = np.sort(w0[ok]), np.sort(w1[ok])

    def area(x):
        """Integral from 0 to x of the number of patients present: sum_i (x - w0_i)+ - (x - w1_i)+."""
        def ramp(a):                                # sum over sorted a of max(x - a, 0)
            n = np.searchsorted(a, x, side="right")
            csum = np.concatenate([[0.0], np.cumsum(a)])
            return n * x - csum[n]
        return ramp(w0) - ramp(w1)

    return np.diff(area(np.asarray(edges, float)))
