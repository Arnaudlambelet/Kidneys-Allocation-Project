"""Is a profile of policies an equilibrium? Tools around the Bellman best response.

environment_batch(...)          simulate worlds with the offers log (what Bellman needs)
deviation_test(...)             a whole type switches to another policy: paired gain, 95% CI
model_gain(...)                 one patient switches to the best response: V*(0) - V^pi(0), 95% CI
small_group_deviation(...)      a small group plays another rule in the simulator: the reference test
probe_grid / agreement          compare the decisions of any two policies on fixed situations
path_weights                    how often each situation is actually offered (on-path weights)
compare_values                  a learned V(t) next to Bellman's V*(t)
accept_intervals                waits at which a policy accepts a risky kidney, for printing
acceptance_boundary             most declined kidney a policy still accepts, at each wait (level 1)
patients_per_bin                mean number of patients waiting in each wait bin (list density)
risky_boundary                  acceptance_boundary of risky kidneys at a few waits
certify(...)                    every check above for a profile, per type (used by the experiments)

The offers log is large (about 2 million rows per world at 500 patients/year at level 0),
so the Bellman diagnostics run at 500 patients/year and keep only the fields they use.
"""
import numpy as np
import pandas as pd
from .setting import make_instance
from .engine import simulate
import copy
import dataclasses
from .config import PatientType
from .metrics import compare, mean_ci, aggregate
from .compatibility import type_fields
from .training import evaluate
from .policies.bellman import offer_data, backward, backward_two_states, time_in_bins, best_response

OFFER_FIELDS = ["kidney", "patient", "wait", "risky", "nu", "d", "position", "accepted"]


def environment_batch(params, mechanism, policies, seeds):
    """Simulate each seed with frozen policies and the offers log (trimmed to OFFER_FIELDS)."""
    for pol in policies:
        pol.set_mode("eval")
    mechanism.set_mode("eval")
    batch = []
    for s in seeds:
        inst = make_instance(params, s)
        raw = simulate(params, inst, mechanism, policies, np.random.default_rng(s),
                       record_offers=True)
        raw["offers"] = {f: raw["offers"][f] for f in OFFER_FIELDS}
        batch.append((inst, raw))
    return batch


def deviation_test(params, mechanism, policies, j, deviant, seeds):
    """Every patient of type j switches to `deviant`, the others keep their policy.
    Returns metrics.compare(base, deviated): row welfare_<type j> is the gain, with a paired
    95% CI over the seeds. All other rows show the side effects (other types, discards).
    Note: a whole type switching also changes the environment, so this is not a strict
    Nash deviation; model_gain() is."""
    base = evaluate(params, mechanism, policies, seeds)
    switched = list(policies)
    switched[j] = deviant
    return compare(base, evaluate(params, mechanism, switched, seeds))


def initial_values(batch, j, params, mechanism):
    """V^pi(0) and V*(0) of type j from its own offers: Bellman with two states under Pi
    (bellman.backward_two_states), the usual one otherwise."""
    t = params.patient_types[j]
    if mechanism.excludes_risky_decliners:
        data = offer_data(batch, j, params, eligibility=True)
        return backward_two_states(data, t.delta, "policy")[0][0], backward_two_states(data, t.delta)[0][0]
    data = offer_data(batch, j, params)
    return backward(data, t.delta, accept="policy")[0], backward(data, t.delta, accept="best")[0]


def model_gain(params, mechanism, policies, seeds):
    """Gain of a single patient who deviates to the best response, per type: V*(0) - V^pi(0),
    estimated on each seed's world, then paired over seeds (metrics.compare). Own offers only and
    optimistic: V* is a maximum over noisy estimates, so it is >= V^pi by construction (+0.01 measured
    at AJQ's equilibrium 2 where simulation shows no gain). Kept for the per-profile printout; the
    headline equilibrium test is small_group_deviation. Rows value_<type>.
    Blind spot: it only sees the offers of the type's own patients, so it cannot value waits
    the type never reaches. At level 1 it reports no gain while waiting for a fresh safe
    kidney gains +0.15 (small_group_deviation is the reference test)."""
    current, best = [], []
    for s in seeds:
        batch = environment_batch(params, mechanism, policies, [s])
        cur, opt = {}, {}
        for j, t in enumerate(params.patient_types):
            cur[f"value_{t.name}"], opt[f"value_{t.name}"] = initial_values(batch, j, params, mechanism)
        current.append(cur)
        best.append(opt)
    return compare(current, best)


def small_group_deviation(params, mechanism, policies, j, rule, seeds, share=0.03):
    """Reference equilibrium test: a small group of patients, identical to type j (same delta
    and nu, or the same nu distribution when nu is drawn per patient), plays `rule`, everybody else keeps their policy. Returns the welfare gain of the
    group over type j's patients in the same worlds (mean, 95% CI over seeds, n). The group is
    small, so the environment hardly moves (a unilateral deviation), and nothing is modelled:
    the gain is simulated. At an equilibrium no rule gains, e.g. the Bellman best response."""
    share = min(share, params.patient_types[j].share / 2)    # a small type keeps half its patients
    q = copy.deepcopy(params)
    q.patient_types[j].share -= share
    q.patient_types.append(dataclasses.replace(params.patient_types[j], name="deviant", share=share, policy=None))
    runs = evaluate(q, mechanism, list(policies) + [rule], seeds)
    name = params.patient_types[j].name
    mean, ci95, n = mean_ci([s["welfare_deviant"] - s[f"welfare_{name}"] for s in runs])
    return {"mean": mean, "ci95": ci95, "n": n}


def probe_grid(params, j, waits=None, d=(0,), bin_width=0.05):
    """Fixed situations for type j: every (organ, d, wait), with the type's nu (and, with
    compatibility on, its blood group and the mean cPRA of its bin).
    Waits default to the middle of each 0.05-year bin up to 4 years."""
    if waits is None:
        waits = np.arange(bin_width / 2, 4.0, bin_width)
    risky, dd, ww = [a.ravel() for a in np.meshgrid([False, True], d, waits, indexing="ij")]
    n = len(ww)
    return {"patient_type": np.full(n, j), "nu": np.full(n, params.patient_types[j].nu),
            "risky": risky, "d": dd, "wait": ww, "position": dd.copy(), **type_fields(params, j, n)}


def path_weights(data, grid):
    """For each grid row, how many offers of the same (organ, wait bin, d) the type actually
    received in the environment (data from bellman.offer_data). Each offer counts for the grid
    d nearest to its number of declines; with a single d in the grid (level 0) every offer of
    that (organ, wait bin) counts. Offers at waits beyond the grid get no row; the second value
    returned is the share of offers the grid covers."""
    n_bins = len(data["bins"])
    d_values = np.unique(grid["d"])
    if len(d_values) > 1:
        midpoints = (d_values[1:] + d_values[:-1]) / 2
        offer_d = np.searchsorted(midpoints, data["offer_declines"])   # index of the nearest d
    else:
        offer_d = np.zeros(len(data["off_bin"]), int)
    counts = np.zeros((2, len(d_values), n_bins))
    np.add.at(counts, (data["off_risky"].astype(int), offer_d, data["off_bin"]), 1)
    rows = np.minimum((grid["wait"] / data["bin_width"]).astype(int), n_bins - 1)
    weights = counts[grid["risky"].astype(int), np.searchsorted(d_values, grid["d"]), rows]
    covered = weights.sum() / max(len(data["off_bin"]), 1)
    return weights, covered


def rule_decisions(policy, grid):
    """The policy's decisions on the grid without decision noise: the checks compare rules."""
    sigma, policy.decision_noise = policy.decision_noise, 0.0
    try:
        return policy.decide(grid, np.random.default_rng(0))
    finally:
        policy.decision_noise = sigma


def agreement(policy_a, policy_b, grid, weights=None):
    """Share of grid situations where the two policies decide the same.
    Returns a dict: uniform (all rows), uniform_risky (risky rows), on_path (rows weighted by
    `weights`, e.g. from path_weights; NaN if none) and a DataFrame of the disagreements."""
    a, b = rule_decisions(policy_a, grid), rule_decisions(policy_b, grid)
    same = a == b
    out = {"uniform": same.mean(), "uniform_risky": same[grid["risky"]].mean(),
           "on_path": np.nan}
    if weights is not None and weights.sum() > 0:
        out["on_path"] = np.average(same, weights=weights)
    diff = ~same
    out["disagree"] = pd.DataFrame({
        "organ": np.where(grid["risky"][diff], "risky", "safe"), "d": grid["d"][diff],
        "wait": grid["wait"][diff], "a": a[diff], "b": b[diff],
        "weight": weights[diff] if weights is not None else np.nan})
    return out


def decision_agreement(policy, best, grid, weights):
    """On-path agreement restricted to the situations where the decision is not trivial: the risky
    offers of the grid (a fresh safe kidney is accepted by every rule here), weighted by how often the
    type meets them (weights from path_weights). With best = the pooled best response (offers of every
    type, valid when the order ignores the type) this sees the waits the type's own patients rarely
    reach, where the own-offer agreement is blind. NaN when no risky offer is on the path."""
    risky = grid["risky"]
    sub = {f: v[risky] for f, v in grid.items()}
    return agreement(policy, best, sub, weights[risky])["on_path"]


def compare_values(V_a, V_b, bin_width=0.05, waits=(0, 0.25, 0.5, 1, 1.5, 2, 3), upto=2.0):
    """Table of V_a(t), V_b(t) and V_b - V_a at a few waits, and the mean absolute
    difference over the bins of [0, upto) years."""
    b = (np.asarray(waits) / bin_width).astype(int)
    table = pd.DataFrame({"wait": waits, "a": V_a[b], "b": V_b[b], "b - a": V_b[b] - V_a[b]})
    n = int(round(upto / bin_width))
    return table, np.abs(V_b[:n] - V_a[:n]).mean()


def accept_intervals(policy, grid):
    """Text: the waits (on the grid, d = 0) where the policy accepts a risky kidney."""
    rows = grid["risky"] & (grid["d"] == 0)
    waits = grid["wait"][rows]
    yes = rule_decisions(policy, {f: v[rows] for f, v in grid.items()})
    if yes.all():
        return "always"
    if not yes.any():
        return "never"
    half = (waits[1] - waits[0]) / 2
    parts, start = [], None
    for i, ok in enumerate(yes):
        if ok and start is None:
            start = max(waits[i] - half, 0.0)
        if start is not None and (not ok or i == len(yes) - 1):
            end = waits[i] - half if not ok else waits[i] + half
            parts.append(f"{start:.2f} to {end:.2f}")
            start = None
    return "wait in " + ", ".join(parts)


def acceptance_boundary(policy, grid):
    """Most declined kidney the policy still accepts, for each wait and organ of the grid
    (probe_grid with several d): a DataFrame indexed by wait, columns safe and risky, -1 when
    even a fresh kidney is refused. Asks the policy's decide(), so it works for any policy;
    it assumes the accepted d form an interval from 0, as for every threshold-type rule."""
    accept = rule_decisions(policy, grid)
    table = pd.DataFrame({"wait": grid["wait"], "organ": np.where(grid["risky"], "risky", "safe"),
                          "d": np.where(accept, grid["d"], -1)})
    return table.groupby(["wait", "organ"]).d.max().unstack()[["safe", "risky"]]


def learned_rule(policy, params, j, name, waits):
    """The rule of type j as a flat dict, the same for every agent (asked through decide()):
      frontier_risky_<name>_<w>: the most declined risky kidney it accepts at wait w, in rounds
                                 (-1: refuses even a fresh one);
      refuses_fresh_risky_from_<name>: the first wait (0.05-year bins up to 4 years) from which it
                                 refuses a fresh risky kidney (inf: never);
      value_<name>_<w>: its value of waiting V(w) for the agents that keep one (threshold, both
                                 Q-learnings), NaN otherwise."""
    waits = np.asarray(waits, float)
    frontier = acceptance_boundary(policy, probe_grid(params, j, waits=waits + 0.025,
                                                      d=np.arange(0, params.expiry_rounds + 1)))["risky"].values
    fresh = probe_grid(params, j)
    risky = fresh["risky"]
    refuses = np.flatnonzero(~rule_decisions(policy, fresh)[risky])
    row = {f"refuses_fresh_risky_from_{name}":
           round(fresh["wait"][risky][refuses[0]] - 0.025, 3) if len(refuses) else np.inf}
    table = getattr(policy, "V", None)
    table = getattr(policy, "W", None) if table is None else table
    if callable(table):                  # value network: W(obs), read at the same waits (risky rows)
        grid = probe_grid(params, j, waits=waits + 0.025)
        values = np.asarray(table(grid), float)[grid["risky"]]
    elif table is not None:              # a table on 0.05-year wait bins
        values = [table[min(int((w + 0.025) / policy.bin_width), len(table) - 1)] for w in waits]
    else:
        values = np.full(len(waits), np.nan)
    for w, d, v in zip(waits, frontier, values):
        row[f"frontier_risky_{name}_{w:g}"] = int(d)
        row[f"value_{name}_{w:g}"] = float(v)
    return row


def patients_per_bin(batch, params, bin_width=0.05, max_wait=15.0):
    """Mean number of patients (all types) waiting in each wait bin at any moment, measured on
    patients arriving after the warm-up. Those can be at wait t only during the last
    horizon - warmup - t years of a world, so the time they spend in the bin is divided by
    that duration (and by the number of worlds)."""
    bins = np.arange(0, max_wait, bin_width)
    total = np.zeros(len(bins))
    for inst, raw in batch:
        late = inst.p_arrival > params.warmup
        total += time_in_bins(raw["patients"]["end"][late] - inst.p_arrival[late], bins, bin_width)
    observed = len(batch) * np.maximum(params.horizon - params.warmup - bins, bin_width)
    return total / observed


def risky_boundary(policy, params, j, waits):
    """Most declined risky kidney the policy accepts at each of these waits (-1: refuses even a
    fresh one), on a grid of d from 0 to expiry_rounds in steps of 2."""
    grid = probe_grid(params, j, waits=np.asarray(waits) + 0.025,
                      d=np.arange(0, params.expiry_rounds + 1, 2))
    return acceptance_boundary(policy, grid)["risky"].values


def certify(params, mechanism, policies, env_seeds, eval_seeds, group_share=0.03,
            waits=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5)):
    """Every check of a profile (trained or fixed), as the experiments print it.
    Returns (summaries, outcomes, rows):
      summaries  metrics.summarize of each evaluation world (for paired comparisons)
      outcomes   mean of every measure, plus "discards" (risky discarded in each world) and "regime"
                 (uncongested / congested: risky discarded below / above 50% in every world;
                 bistable: both happen)
      rows       one dict per type (Bellman with two states under Pi; under screening the Bellman
                 numbers are not valid, outcomes["bellman_valid"] is False, and "pooled" uses
                 the type's own offers): V^pi(0) and V*(0) from the type's own offers, one-patient gain
                 (model_gain), whole-type gain (deviation_test), small group playing the best
                 response from its own offers and the pooled one (the reference test), agreement
                 with the own-offer best response (uniform and on-path), on-path agreement with the
                 pooled best response on the risky offers (decision_agreement), and the rules of the
                 policy, of the own-offer and of the pooled best response (risky kidneys accepted:
                 waits at level 0, d-boundaries at `waits` with deterioration)."""
    summaries = evaluate(params, mechanism, policies, eval_seeds)
    outcomes = aggregate(summaries)["mean"].to_dict()
    outcomes["discards"] = [run["discard_risky"] for run in summaries]
    congested = np.array(outcomes["discards"]) > 0.5
    outcomes["regime"] = "congested" if congested.all() else ("bistable" if congested.any() else "uncongested")
    batch = environment_batch(params, mechanism, policies, env_seeds)
    gains = model_gain(params, mechanism, policies, eval_seeds)
    d = (0,) if params.eta == 0 else np.arange(0, params.expiry_rounds + 1, 2)
    rule = ((lambda pol, j: accept_intervals(pol, probe_grid(params, j))) if params.eta == 0 else
            (lambda pol, j: risky_boundary(pol, params, j, waits).tolist()))
    two_states = mechanism.excludes_risky_decliners
    outcomes["bellman_valid"] = not mechanism.offers_depend_on_decisions
    rows = []
    for j, t in enumerate(params.patient_types):
        data = offer_data(batch, j, params)
        own = best_response(batch, j, params, two_states=two_states)
        # pooling the types' offers needs an order that ignores the type; otherwise own offers
        pooled = best_response(batch, j, params, pooled=mechanism.type_blind, two_states=two_states)
        grid = probe_grid(params, j, d=d)
        weights, _ = path_weights(data, grid)
        agree = agreement(policies[j], own, grid, weights)
        agree_pooled = decision_agreement(policies[j], pooled, grid, weights)
        value_policy, value_best = initial_values(batch, j, params, mechanism)
        rows.append({
            "type": t.name,
            "value_policy": value_policy, "value_best": value_best,
            "one_patient": gains.loc[f"value_{t.name}"].to_dict(),
            "whole_type": deviation_test(params, mechanism, policies, j, own, eval_seeds)
                          .loc[f"welfare_{t.name}"].to_dict(),
            "group_own": small_group_deviation(params, mechanism, policies, j, own, eval_seeds, group_share),
            "group_pooled": small_group_deviation(params, mechanism, policies, j, pooled, eval_seeds, group_share),
            "agree_uniform": agree["uniform"], "agree_on_path": agree["on_path"],
            "agree_pooled_on_path": agree_pooled,
            "rule": rule(policies[j], j), "own_rule": rule(own, j), "pooled_rule": rule(pooled, j),
            "own": own, "pooled": pooled})
    return summaries, outcomes, rows
