"""Bellman best response: the optimal accept/decline rule of one patient type when
everybody else's policy is frozen (the "environment").

From simulated worlds recorded with the offers log we estimate, for each wait bin b:
  exposure[b]   total time patients of the type spent waiting in bin b
  offers        every offer they were shown: its wait bin, its value x = u * kappa(d)
                (u = 1 for a safe kidney, nu for a risky one), and whether it was accepted
Then backward() goes from long waits to short ones and computes
  V*(t)  = value of still waiting at t when the patient decides optimally, and
  V^pi(t) = value of still waiting at t under the policy that produced the data.

Why this is a valid best response for one patient: who is offered a kidney depends
on the others' decisions, never on this patient's own past declines (at level 0 with
FCFS the patients ahead stay the same). So the offer rates measured on everybody
are the offer rates a single deviating patient would face.
"""
import numpy as np
from .base import Policy
from ..setting import kappa
from ..offers import available_offers


def time_in_bins(stay, bins, bin_width):
    """Total time a group of patients spent in each wait bin, given how long each stayed."""
    end = bins[-1] + bin_width
    full = len(stay) - np.searchsorted(np.sort(stay), bins + bin_width)   # stayed the whole bin
    inside = stay < end                                                   # left before max_wait
    b = (stay[inside] / bin_width).astype(int)
    partial = np.bincount(b, weights=stay[inside] - bins[b], minlength=len(bins))
    return bin_width * full + partial


def offer_data(batch, j, params, bin_width=0.05, max_wait=15.0, pooled=False):
    """Exposure and offers per wait bin for patient type j, from a batch of
    (instance, raw outputs) simulated with record_offers=True.
    Only patients arriving after the warm-up count. Censored patients count until the
    horizon: the rates stay unbiased (unlike a Monte Carlo average of final utilities).

    pooled=True: exposure and offers of patients of EVERY type, valued with type j's nu.
    Under FCFS the offers a patient gets at a given wait depend on who waits longer, not on
    her own type, so other types show what type j would be offered at waits it rarely
    reaches (at level 1 no unhealthy patient waits until the safe kidneys come; the healthy
    do). Only valid for mechanisms that ignore the type. The values are optimistic (at level 0
    the pooled V*(0) of the unhealthy is 0.04 too high): use the resulting rule as a candidate
    and judge it with diagnostics.small_group_deviation."""
    bins = np.arange(0, max_wait, bin_width)
    exposure = np.zeros(len(bins))
    off_bin, off_x, off_risky, off_acc, declines = [], [], [], [], []
    for inst, raw in batch:
        o = raw["offers"]
        if not o:
            raise ValueError("offer_data needs worlds simulated with record_offers=True")
        mine = ((inst.p_type == j) | pooled) & (inst.p_arrival > params.warmup)
        exposure += time_in_bins(raw["patients"]["end"][mine] - inst.p_arrival[mine],
                                 bins, bin_width)
        keep = mine[o["patient"]]
        if "position" in o:          # batch mechanisms: drop offers the patient could not have got
            keep &= available_offers(raw)
        risky = o["risky"][keep]
        nu = params.patient_types[j].nu if pooled else o["nu"][keep]   # value for type j
        u = np.where(risky, nu, 1.0)
        off_x.append(u * kappa(o["d"][keep], params.eta))
        off_bin.append(np.minimum((o["wait"][keep] / bin_width).astype(int), len(bins) - 1))
        off_risky.append(risky)
        off_acc.append(o["accepted"][keep])
        declines.append(o["d"][keep])
    return {"bins": bins, "bin_width": bin_width, "exposure": exposure,
            "off_bin": np.concatenate(off_bin), "off_x": np.concatenate(off_x),
            "off_risky": np.concatenate(off_risky), "off_accepted": np.concatenate(off_acc),
            "offer_declines": np.concatenate(declines)}


def backward(data, delta, accept="best", min_exposure=1.0):
    """V[b] = value of still waiting at the start of wait bin b (same bins as LearnedThreshold).
    accept="best":   in each bin, the best cutoff: accept the k most valuable offers, for the
                     k that maximises V[b] -> V* (best response)
    accept="policy": offers accepted in the data are accepted -> V^pi (current policy)

    Within a bin, accepted offers arrive at rate H = (number accepted) / exposure and
    bring utility at rate A = (sum of their x) / exposure; the patient leaves at rate delta.
    With rates constant in the bin, the value equation -V' = A - (H + delta) V solves exactly:
        V[b] = V[b+1] e^{-(H+delta) w} + A / (H+delta) (1 - e^{-(H+delta) w}).
    The best cutoff is exact for this model. (Comparing each offer with V[b+1], the value at
    the start of the NEXT bin, ignores the time left in the bin: a bias of order delta * w that
    is invisible at level 0 but as large as the effect when kidneys deteriorate, where the
    decision weighs a quality gain of order delta * w per bin; the synthetic test of Segura's
    stopping rule in tests/test_level1_validation.py catches it.)
    This stays stable when almost everybody is transplanted within one bin (FCFS safe
    kidneys), where a plain Euler step would not.
    Bins with less than min_exposure patient-years reuse the offers of the last
    well-observed bin (lesson 3: never trust an unobserved bin). V after max_wait is 0.

    Note: accept="policy" assumes that an accepted offer is a transplant. That holds with
    one patient per round (FCFS). With batch mechanisms (k > 1) several patients of a round
    may accept and only the first gets the kidney: V^pi must then use the offers that
    actually ended in a transplant, not the accepted column.
    """
    w, exposure = data["bin_width"], data["exposure"]
    n = len(data["bins"])
    seen = exposure >= min_exposure
    if not seen[0]:
        raise ValueError("no patient observed at the shortest waits")
    src = np.maximum.accumulate(np.where(seen, np.arange(n), 0))   # bin whose data we use

    # offers grouped by wait bin
    order = np.argsort(data["off_bin"], kind="stable")
    cuts = np.searchsorted(data["off_bin"][order], np.arange(n + 1))
    x_sorted, acc_sorted = data["off_x"][order], data["off_accepted"][order]

    V = np.zeros(n + 1)
    for b in range(n - 1, -1, -1):
        s = src[b]
        x = x_sorted[cuts[s]:cuts[s + 1]]
        if accept == "best":
            x = np.sort(x)[::-1]                          # accept the k best, k = 0, 1, ...
            H = np.arange(len(x) + 1) / exposure[s]
            A = np.r_[0.0, np.cumsum(x)] / exposure[s]
        else:
            take = acc_sorted[cuts[s]:cuts[s + 1]]
            H = np.array([take.sum()]) / exposure[s]
            A = np.array([x[take].sum()]) / exposure[s]
        rate = H + delta
        decay = np.exp(-rate * w)
        values = V[b + 1] * decay + A / rate * (1 - decay)   # rate >= delta > 0
        V[b] = values.max()
    return V[:n]


class BellmanPolicy(Policy):
    """Accept an offer iff its value u * kappa(d) is at least the value of waiting V(wait)."""

    def __init__(self, V, bin_width, eta):
        self.V = np.asarray(V, float)
        self.bin_width = bin_width
        self.eta = eta

    def value(self, wait):
        b = np.minimum((wait / self.bin_width).astype(int), len(self.V) - 1)
        return self.V[b]

    def decide(self, obs, rng):
        u = np.where(obs["risky"], obs["nu"], 1.0)
        return u * kappa(obs["d"], self.eta) >= self.value(obs["wait"])

    def state(self):
        return {"V": self.V.copy()}


def best_response(batch, j, params, bin_width=0.05, max_wait=15.0, pooled=False):
    """Bellman best response of type j to the environment that produced the batch
    (pooled: from every type's offers, see offer_data)."""
    data = offer_data(batch, j, params, bin_width, max_wait, pooled)
    V = backward(data, params.patient_types[j].delta, accept="best")
    return BellmanPolicy(V, bin_width, params.eta)
