"""Diagnostics (simulation guide Section 8, CLAUDE.md step 8): is it an equilibrium, and do
two policies decide the same way?

  - deviation test: for each type, the Bellman best response to the final environment.
    Gain = what a patient of that type would win by switching to it. A gain close to zero
    means equilibrium (and, for a learner, that it converged to the optimal rule);
  - probe grid: a fixed list of situations (type, nu, kidney type, d, wait) asked to every
    policy, so decisions can be compared across rounds and between learners.
"""
import copy
import numpy as np
from .setting import make_instance
from .engine import simulate
from .policies.bellman import Bellman
from . import metrics


def simulate_batch(params, mechanism, policies, seeds, record_offers=True):
    batch = []
    for s in seeds:
        inst = make_instance(params, s)
        batch.append((inst, simulate(params, inst, mechanism, policies,
                                     np.random.default_rng(s), record_offers=record_offers)))
    return batch


def best_responses(params, batch):
    """One Bellman best response per type, fitted to the environment of `batch`."""
    out = []
    for j in range(len(params.patient_types)):
        br = Bellman(j, params, step=1.0, memory=0.0)      # the final environment only
        br.update(batch)
        br.set_mode("eval")
        out.append(br)
    return out


def deviation_test(params, mechanism, policies, seeds, simulate_gain=True):
    """Per type: the model gain (a single patient switches to the best response: value at
    wait 0, best minus current rule, in the same Bellman model) and, if asked, the simulated
    gain (the WHOLE type switches, on the same seeds; this also moves the environment)."""
    for pol in policies:
        pol.set_mode("eval")
    batch = simulate_batch(params, mechanism, policies, seeds)
    brs = best_responses(params, batch)
    rows = []
    for j, (pol, br) in enumerate(zip(policies, brs)):
        row = {"type": params.patient_types[j].name,
               "model_gain": float(br.V[0] - br.policy_values(batch, pol)[0]),
               "welfare": float(np.mean([metrics.welfare(i, r, params, j) for i, r in batch]))}
        if simulate_gain:
            deviated = list(policies)
            deviated[j] = br
            dev = simulate_batch(params, mechanism, deviated, seeds, record_offers=False)
            row["welfare_deviating"] = float(np.mean([metrics.welfare(i, r, params, j) for i, r in dev]))
            row["sim_gain"] = row["welfare_deviating"] - row["welfare"]
        rows.append(row)
    return rows, brs, batch


def probe_grid(params, waits=None, rounds=None):
    """Fixed situations for every type: kidney safe or risky, d in `rounds`, wait in `waits`.
    Default: waits 0 to 3 years every 0.05; d = 0 and, with deterioration, a quarter and a
    half of the rounds before expiry."""
    waits = np.round(np.arange(0, 3.0001, 0.05), 4) if waits is None else np.asarray(waits)
    if rounds is None:
        rounds = [0] if params.eta == 0 else [0, params.expiry_rounds // 4, params.expiry_rounds // 2]
    rows = [(j, t.nu, risky, d, w) for j, t in enumerate(params.patient_types)
            for risky in (False, True) for d in rounds for w in waits]
    j, nu, risky, d, w = map(np.array, zip(*rows))
    return {"patient_type": j, "nu": nu.astype(float), "risky": risky.astype(bool),
            "d": d.astype(int), "wait": w.astype(float), "position": np.zeros(len(j), int)}


def decisions(policy, grid, type_index, rng=None):
    rows = grid["patient_type"] == type_index
    return policy.decide({f: v[rows] for f, v in grid.items()}, rng or np.random.default_rng(0))


def agreement(policy_a, policy_b, grid, type_index, mask=None):
    """Share of this type's probe situations where both policies give the same answer
    (optionally only where `mask`, a bool array over this type's rows, is True)."""
    a, b = decisions(policy_a, grid, type_index), decisions(policy_b, grid, type_index)
    same = a == b
    return float(same[mask].mean()) if mask is not None else float(same.mean())


def decisive(best_response, grid, type_index, margin=0.01):
    """Probe rows where the best response is NOT nearly indifferent: the kidney's value
    u * kappa(d) and the value of waiting V(wait) differ by more than `margin`. Where they
    are within the margin, both answers are (almost) optimal and simulation noise decides."""
    from .setting import kappa
    rows = grid["patient_type"] == type_index
    g = {f: v[rows] for f, v in grid.items()}
    value = np.where(g["risky"], g["nu"], 1.0) * kappa(g["d"], best_response.eta)
    return np.abs(value - best_response.value(g["wait"])) > margin


def offered(params, batch, grid, type_index, min_offers=20, width=0.05):
    """Probe rows of this type that describe a situation that really happens in `batch`:
    at least `min_offers` offers of that kidney kind at that wait (to any patient: under a
    type-blind mechanism a patient of this type there would face them). Other probes
    (e.g. a safe kidney offered after 0.2 years, which never happens under FCFS) cannot
    change anyone's outcome, so a disagreement there means nothing."""
    from .offers import available_offers
    o = [available_offers(r, params) for _, r in batch]
    wait = np.concatenate([x["wait"] for x in o])
    risky = np.concatenate([x["risky"] for x in o])
    n = int(15.0 / width) + 1
    counts = np.zeros((2, n))
    np.add.at(counts, (risky.astype(int), np.minimum((wait / width).astype(int), n - 1)), 1)
    rows = grid["patient_type"] == type_index
    b = np.minimum((grid["wait"][rows] / width).astype(int), n - 1)
    return counts[grid["risky"][rows].astype(int), b] >= min_offers


def copy_policies(policies):
    return [copy.deepcopy(p) for p in policies]
