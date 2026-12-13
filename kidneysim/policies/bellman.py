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


def offer_data(batch, j, params, bin_width=0.05, max_wait=15.0, pooled=False, eligibility=False):
    """Exposure and offers per wait bin for patient type j, from a batch of
    (instance, raw outputs) simulated with record_offers=True.
    Only patients arriving after the warm-up count. Censored patients count until the
    horizon: the rates stay unbiased (unlike a Monte Carlo average of final utilities).

    pooled=True: exposure and offers of patients of EVERY type, valued with type j's nu (with
    compatibility on, every sub-type of the same blood group and cPRA bin as j).
    Under FCFS the offers a patient gets at a given wait depend on who waits longer, not on
    her own type, so other types show what type j would be offered at waits it rarely
    reaches (at level 1 no unhealthy patient waits until the safe kidneys come; the healthy
    do). Only valid for mechanisms that ignore the type. The values are optimistic (at level 0
    the pooled V*(0) of the unhealthy is 0.04 too high): use the resulting rule as a candidate
    and judge it with diagnostics.small_group_deviation.

    eligibility=True (mechanism Pi): also the exposure while still eligible for risky kidneys, i.e.
    before the patient's first decline of a risky kidney (exposure_eligible)."""
    bins = np.arange(0, max_wait, bin_width)
    exposure = np.zeros(len(bins))
    exposure_eligible = np.zeros(len(bins))
    off_bin, off_x, off_risky, off_acc, declines = [], [], [], [], []
    # pooled: only the types facing the same offers, i.e. with compatibility on the sub-types of
    # the same blood group and cPRA bin (every type when compatibility is off)
    tj = params.patient_types[j]
    same = np.array([(t.blood_group, t.cpra_bin) == (tj.blood_group, tj.cpra_bin) for t in params.patient_types])
    for inst, raw in batch:
        o = raw["offers"]
        if not o:
            raise ValueError("offer_data needs worlds simulated with record_offers=True")
        mine = (same[inst.p_type] if pooled else inst.p_type == j) & (inst.p_arrival > params.warmup)
        stay = raw["patients"]["end"][mine] - inst.p_arrival[mine]
        exposure += time_in_bins(stay, bins, bin_width)
        if eligibility:            # eligible until the first decline of a risky kidney
            first = np.full(len(inst.p_arrival), np.inf)
            decline = o["risky"] & ~o["accepted"]
            np.minimum.at(first, o["patient"][decline], o["wait"][decline])
            exposure_eligible += time_in_bins(np.minimum(stay, first[mine]), bins, bin_width)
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
            "offer_declines": np.concatenate(declines),
            "exposure_eligible": exposure_eligible if eligibility else None}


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


def backward_two_states(data, delta, accept="best", min_exposure=1.0):
    """Bellman for Pi, where a patient who declines a risky kidney never gets one again.
    Returns (V_eligible, V_ineligible) per wait bin. data: offer_data(..., eligibility=True).
    Safe kidneys go FCFS to everybody, so both states face the same stream of safe offers (rate per
    unit of total exposure); risky offers reach eligible patients only (rate per unit of eligible
    exposure). V_ineligible = backward() on the safe offers alone. In a bin of the eligible state,
    declining a risky offer moves the patient to the ineligible state, taken at its mean value over
    the bin, Vi; accepting instead leaves the total rate unchanged (one transition less, one
    acceptance more), so accepting a risky offer iff its value >= Vi is exactly optimal; the safe
    offers keep the best cutoff of backward(). accept="policy": the offers accepted in the data,
    the declined risky ones as transitions. With no risky decline (nobody becomes ineligible) this
    is backward() exactly."""
    safe = {k: data[k] for k in ("bins", "bin_width", "exposure")}
    keep = ~data["off_risky"]
    safe.update({k: data[k][keep] for k in ("off_bin", "off_x", "off_accepted")})
    V_ineligible = np.r_[backward(safe, delta, accept, min_exposure), 0.0]
    w, exposure, eligible = data["bin_width"], data["exposure"], data["exposure_eligible"]
    n = len(data["bins"])
    if eligible[0] < min_exposure:
        raise ValueError("no eligible patient observed at the shortest waits")
    src = np.maximum.accumulate(np.where(exposure >= min_exposure, np.arange(n), 0))
    src_eligible = np.maximum.accumulate(np.where(eligible >= min_exposure, np.arange(n), 0))
    by_bin = lambda mask, b: np.flatnonzero(mask & (data["off_bin"] == b))
    risky = data["off_risky"]
    V = np.zeros(n + 1)
    for b in range(n - 1, -1, -1):
        s, e = src[b], src_eligible[b]
        xs, acc_s = data["off_x"][by_bin(~risky, s)], data["off_accepted"][by_bin(~risky, s)]
        xr, acc_r = data["off_x"][by_bin(risky, e)], data["off_accepted"][by_bin(risky, e)]
        Vi = (V_ineligible[b] + V_ineligible[b + 1]) / 2
        take_r = xr >= Vi if accept == "best" else acc_r
        H_r, A_r = take_r.sum() / eligible[e], xr[take_r].sum() / eligible[e]
        R = (~take_r).sum() / eligible[e]            # declined risky offers: to the ineligible state
        if accept == "best":
            xs = np.sort(xs)[::-1]                    # accept the k best safe offers, k = 0, 1, ...
            H_s, A_s = np.arange(len(xs) + 1) / exposure[s], np.r_[0.0, np.cumsum(xs)] / exposure[s]
        else:
            H_s, A_s = np.array([acc_s.sum()]) / exposure[s], np.array([xs[acc_s].sum()]) / exposure[s]
        rate = H_s + H_r + R + delta
        decay = np.exp(-rate * w)
        V[b] = (V[b + 1] * decay + (A_s + A_r + R * Vi) / rate * (1 - decay)).max()
    return V[:n], V_ineligible[:n]


class BellmanPolicy(Policy):
    """Accept an offer iff its value u * kappa(d) is at least the value of waiting V(wait).
    With V_ineligible (Pi): a risky offer is compared with V_ineligible (declining it makes the
    patient ineligible), a safe one with V if the patient is still eligible (obs eligible_risky,
    shown by Pi; eligible when absent), with V_ineligible otherwise."""

    def __init__(self, V, bin_width, eta, V_ineligible=None, decision_noise=0.0):
        self.V = np.asarray(V, float)
        self.decision_noise = decision_noise   # the best response decides with the patients' noise
        self.V_ineligible = None if V_ineligible is None else np.asarray(V_ineligible, float)
        self.bin_width = bin_width
        self.eta = eta

    def value(self, wait, V=None):
        V = self.V if V is None else V
        b = np.minimum((wait / self.bin_width).astype(int), len(V) - 1)
        return V[b]

    def decide(self, obs, rng):
        u = np.where(obs["risky"], obs["nu"], 1.0)
        x = u * kappa(obs["d"], self.eta)
        if self.V_ineligible is None:
            return self.accepts(x, self.value(obs["wait"]), rng)
        eligible = np.asarray(obs.get("eligible_risky", np.ones(len(x), bool)))
        ineligible_value = self.value(obs["wait"], self.V_ineligible)
        return self.accepts(x, np.where(np.asarray(obs["risky"]) | ~eligible, ineligible_value,
                                        self.value(obs["wait"])), rng)

    def state(self):
        return {"V": self.V.copy()}


def best_response(batch, j, params, bin_width=0.05, max_wait=15.0, pooled=False, two_states=False):
    """Bellman best response of type j to the environment that produced the batch
    (pooled: from every type's offers, see offer_data; two_states: mechanism Pi)."""
    data = offer_data(batch, j, params, bin_width, max_wait, pooled, eligibility=two_states)
    if two_states:
        V, V_ineligible = backward_two_states(data, params.patient_types[j].delta)
        return BellmanPolicy(V, bin_width, params.eta, V_ineligible, params.decision_noise)
    V = backward(data, params.patient_types[j].delta, accept="best")
    return BellmanPolicy(V, bin_width, params.eta, decision_noise=params.decision_noise)
