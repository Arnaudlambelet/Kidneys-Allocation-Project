"""Is a profile of policies an equilibrium? Tools around the Bellman best response.

environment_batch(...)          simulate worlds with the offers log (what Bellman needs)
deviation_test(...)             a whole type switches to another policy: paired gain, 95% CI
model_gain(...)                 one patient switches to the best response: V*(0) - V^pi(0), 95% CI
probe_grid / agreement          compare the decisions of any two policies on fixed situations
path_weights                    how often each situation is actually offered (on-path weights)
compare_values                  a learned V(t) next to Bellman's V*(t)
accept_intervals                waits at which a policy accepts a risky kidney, for printing

The offers log is large (about 2 million rows per world at 500 patients/year at level 0),
so the Bellman diagnostics run at 500 patients/year and keep only the fields they use.
"""
import numpy as np
import pandas as pd
from .setting import make_instance
from .engine import simulate
from .metrics import compare
from .training import evaluate
from .policies.bellman import offer_data, backward

OFFER_FIELDS = ["patient", "wait", "risky", "nu", "d", "accepted"]


def environment_batch(params, mechanism, policies, seeds):
    """Simulate each seed with frozen policies and the offers log (trimmed to OFFER_FIELDS)."""
    for pol in policies:
        pol.set_mode("eval")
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


def model_gain(params, mechanism, policies, seeds):
    """Gain of a single patient who deviates to the best response, per type: V*(0) - V^pi(0),
    estimated on each seed's world, then paired over seeds (metrics.compare).
    Rows value_<type>. It is >= 0 by construction (the best response is best on its own data)."""
    current, best = [], []
    for s in seeds:
        batch = environment_batch(params, mechanism, policies, [s])
        cur, opt = {}, {}
        for j, t in enumerate(params.patient_types):
            data = offer_data(batch, j, params)
            cur[f"value_{t.name}"] = backward(data, t.delta, accept="policy")[0]
            opt[f"value_{t.name}"] = backward(data, t.delta, accept="best")[0]
        current.append(cur)
        best.append(opt)
    return compare(current, best)


def probe_grid(params, j, waits=None, d=(0,), bin_width=0.05):
    """Fixed situations for type j: every (organ, d, wait), with the type's nu.
    Waits default to the middle of each 0.05-year bin up to 4 years."""
    if waits is None:
        waits = np.arange(bin_width / 2, 4.0, bin_width)
    risky, dd, ww = [a.ravel() for a in np.meshgrid([False, True], d, waits, indexing="ij")]
    n = len(ww)
    return {"patient_type": np.full(n, j), "nu": np.full(n, params.patient_types[j].nu),
            "risky": risky, "d": dd, "wait": ww, "position": dd.copy()}


def path_weights(data, grid):
    """For each grid row, how many offers of the same (organ, wait bin) the type actually
    received in the environment (data from bellman.offer_data). Offers at waits beyond the
    grid get no row; the second value returned is the share of offers the grid covers."""
    w = data["bin_width"]
    n_bins = len(data["bins"])
    counts = np.zeros((2, n_bins))
    np.add.at(counts, (data["off_risky"].astype(int), data["off_bin"]), 1)
    rows = np.minimum((grid["wait"] / w).astype(int), n_bins - 1)
    weights = counts[grid["risky"].astype(int), rows]
    # every (organ, bin) appears once per d value in the grid: count it once
    weights = weights / len(np.unique(grid["d"]))
    covered = weights.sum() / max(len(data["off_bin"]), 1)
    return weights, covered


def agreement(policy_a, policy_b, grid, weights=None):
    """Share of grid situations where the two policies decide the same.
    Returns a dict: uniform (all rows), uniform_risky (risky rows), on_path (rows weighted by
    `weights`, e.g. from path_weights; NaN if none) and a DataFrame of the disagreements."""
    rng = np.random.default_rng(0)   # policies get an rng; the ones we compare do not use it
    a, b = policy_a.decide(grid, rng), policy_b.decide(grid, rng)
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
    yes = policy.decide({f: v[rows] for f, v in grid.items()}, np.random.default_rng(0))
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
