"""simulate(): processes the events of one instance in time order."""
import numpy as np
from .setting import kappa
from . import compatibility

# patient status
NOT_ARRIVED, WAITING, TRANSPLANTED, EXITED = 0, 1, 2, 3
# kidney outcome
KIDNEY_TRANSPLANTED, EXPIRED, EXHAUSTED = 0, 1, 2


def sorted_events(inst, horizon):
    """(time, kind, id) for every event, in time order.
    kind 0 = patient arrives, 1 = patient deadline, 2 = kidney arrives."""
    n_p, n_k = len(inst.p_arrival), len(inst.k_arrival)
    times = np.concatenate([inst.p_arrival, inst.p_deadline, inst.k_arrival])
    kinds = np.repeat([0, 1, 2], [n_p, n_p, n_k])
    ids = np.concatenate([np.arange(n_p), np.arange(n_p), np.arange(n_k)])
    keep = times <= horizon
    order = np.argsort(times[keep], kind="stable")
    return zip(times[keep][order], kinds[keep][order], ids[keep][order])


def simulate(params, inst, mechanism, policies, rng, record_offers=True):
    mechanism.start_world(params, policies)
    n_p, n_k = len(inst.p_arrival), len(inst.k_arrival)
    status = np.full(n_p, NOT_ARRIVED)
    p = {"end": np.full(n_p, float(params.horizon)), "kidney": np.full(n_p, -1),
         "utility": np.zeros(n_p)}
    k = {"outcome": np.zeros(n_k, int), "rounds": np.zeros(n_k, int),
         "n_offers": np.zeros(n_k, int), "recipient": np.full(n_k, -1)}
    offers = []
    first, n_arrived = 0, 0   # patients are indexed by arrival: the list is a window

    for time, kind, i in sorted_events(inst, params.horizon):
        if kind == 0:
            status[i] = WAITING
            n_arrived = i + 1
        elif kind == 1:
            if status[i] == WAITING:
                status[i] = EXITED
                p["end"][i] = time
        else:
            while first < n_arrived and status[first] != WAITING:
                first += 1        # skip patients who already left the list
            waiting = first + np.flatnonzero(status[first:n_arrived] == WAITING)
            allocate(i, time, waiting, params, inst, mechanism, policies, rng,
                     status, p, k, offers if record_offers else None)

    p["status"] = status   # still WAITING at the end = censored
    k["kappa"] = kappa(k["rounds"], params.eta)
    k["cit"] = params.cit_base + params.cit_per_round * k["rounds"]
    offers = {f: np.concatenate([o[f] for o in offers]) for f in offers[0]} if offers else {}
    return {"patients": p, "kidneys": k, "offers": offers}


def allocate(kid, time, waiting, params, inst, mechanism, policies, rng, status, p, k, offers):
    """Offer one kidney, round by round, until someone accepts or it is discarded."""
    if compatibility.is_on(params):
        # blood group and crossmatch: an incompatible patient is never offered the kidney
        waiting = waiting[compatibility.eligible(kid, waiting, inst, params)]
    order = mechanism.order(kid, waiting, inst, time)
    # offer round of each position, plus one position more: was the chain cut by expiry?
    rounds = mechanism.rounds(len(order) + 1)
    n = int(np.sum(rounds[:-1] < params.expiry_rounds))      # rounds never decrease
    cands, cand_rounds = order[:n], rounds[:n]
    if len(cands) == 0:
        k["outcome"][kid] = EXHAUSTED
        return

    # what each candidate would see; we ask them all at once (vectorized)
    risky = inst.k_risky[kid]
    obs = {"patient_type": inst.p_type[cands], "nu": inst.p_nu[cands],
           "risky": np.full(len(cands), risky),
           "d": cand_rounds,
           "wait": time - inst.p_arrival[cands],
           "position": np.arange(len(cands)),
           # who is asked: lets a learner pick explorers per patient; a policy must never use
           # it to look anything up (the exit times would be data leakage)
           "patient": cands,
           **compatibility.patient_fields(inst, cands, params),
           **mechanism.view(cands)}
    accept = np.zeros(len(cands), bool)
    for j, policy in enumerate(policies):
        rows = obs["patient_type"] == j
        if rows.any():
            accept[rows] = policy.decide({f: v[rows] for f, v in obs.items()}, rng)

    if accept.any():
        winner = np.flatnonzero(accept)[0]        # tie-break: first in order
        d = obs["d"][winner]
        shown = int(np.sum(cand_rounds <= d))     # everyone up to that round saw it
        status[cands[winner]] = TRANSPLANTED
        p["end"][cands[winner]] = time
        p["kidney"][cands[winner]] = kid
        u = inst.p_nu[cands[winner]] if risky else 1.0
        p["utility"][cands[winner]] = u * kappa(d, params.eta)
        k["outcome"][kid], k["recipient"][kid] = KIDNEY_TRANSPLANTED, cands[winner]
    else:
        shown = len(cands)
        d = int(cand_rounds[-1]) + 1              # rounds used
        full = rounds[n] >= params.expiry_rounds  # cut by expiry, not by the end of the list
        k["outcome"][kid] = EXPIRED if full else EXHAUSTED

    k["rounds"][kid], k["n_offers"][kid] = d, shown
    declined = cands[:shown][~accept[:shown]]
    if len(declined):
        mechanism.on_decline(declined, kid, time)
    if offers is not None:
        offers.append({"kidney": np.full(shown, kid), "patient": cands[:shown],
                       "time": np.full(shown, time), "accepted": accept[:shown],
                       **{f: v[:shown] for f, v in obs.items()}})
