"""Draw one instance: arrivals, types, nu, deadlines, kidneys."""
from dataclasses import dataclass
from typing import Optional
import numpy as np
from .compatibility import BLOOD_GROUPS, draw_cpra, cpra_bin


@dataclass
class Instance:
    # patients, sorted by arrival
    p_arrival: np.ndarray    # arrival time (years)
    p_type: np.ndarray       # index in params.patient_types
    p_nu: np.ndarray         # value of a risky kidney for this patient
    p_deadline: np.ndarray   # leaves the list at this time if still waiting
    # kidneys, sorted by arrival
    k_arrival: np.ndarray    # arrival time (years)
    k_risky: np.ndarray      # False = safe, True = risky
    # kidney supply per calendar year (kidney_rate_sd > 0): rate of year y = lambda * factor[y]
    factor_safe: Optional[np.ndarray] = None
    factor_risky: Optional[np.ndarray] = None
    # compatibility (compatibility.py): drawn in every world, used only when it is on
    p_blood: np.ndarray = None    # patient blood group, index in BLOOD_GROUPS
    p_cpra: np.ndarray = None     # patient cPRA in [0, 1]
    k_blood: np.ndarray = None    # kidney blood group
    crossmatch_salt: int = 0      # mixed into the per-pair crossmatch draws of this world


def poisson_times(rate, horizon, rng):
    """Arrival times of a Poisson process with this rate on [0, horizon]."""
    n = rng.poisson(rate * horizon)
    return np.sort(rng.uniform(0, horizon, n))


def piecewise_poisson_times(rate, factors, horizon, rng):
    """Arrival times of a Poisson process whose rate is rate * factors[y] in calendar year y."""
    times = []
    for y, f in enumerate(factors):
        end = min(y + 1.0, horizon)
        n = rng.poisson(rate * f * (end - y))
        times.append(rng.uniform(y, end, n))
    return np.sort(np.concatenate(times))


def yearly_factors(sd, ar, n_years, rng):
    """One log-normal factor per year with mean exactly 1: exp(sd * z - sd^2 / 2), where z is a
    stationary AR(1) with N(0, 1) marginals and correlation ar between consecutive years."""
    z = np.empty(n_years)
    z[0] = rng.standard_normal()
    for y in range(1, n_years):
        z[y] = ar * z[y - 1] + np.sqrt(1 - ar ** 2) * rng.standard_normal()
    return np.exp(sd * z - sd ** 2 / 2)


def supply_factors(params, rng):
    """Factors (safe, risky) per calendar year. independent: one series each. mix: the total
    lambda_s + lambda_r is fixed and only the risky share moves (risky rate lambda_r * f, safe rate
    the rest); f is capped where the safe rate would become negative, which lowers its mean slightly
    (P(f > 2) is 0.7% a year at sd 0.3 when lambda_s = lambda_r)."""
    n_years = int(np.ceil(params.horizon))
    sd, ar = params.kidney_rate_sd, params.kidney_rate_ar
    if params.kidney_rate_mode == "independent":
        return yearly_factors(sd, ar, n_years, rng), yearly_factors(sd, ar, n_years, rng)
    if params.kidney_rate_mode == "mix":
        total = params.lambda_s + params.lambda_r
        risky = np.minimum(yearly_factors(sd, ar, n_years, rng), total / params.lambda_r)
        return (total - params.lambda_r * risky) / params.lambda_s, risky
    raise ValueError(f"unknown kidney_rate_mode {params.kidney_rate_mode!r}: use 'independent' or 'mix'")


def yearly_shares(base, sd, horizon, rng):
    """Patient mix per calendar year: shares proportional to base_j * exp(sd * z_jy - sd^2 / 2), renormalised."""
    base = np.asarray(base, float)
    w = base * np.exp(sd * rng.standard_normal((int(np.ceil(horizon)), len(base))) - sd ** 2 / 2)
    return w / w.sum(axis=1, keepdims=True)


def redraw_by_year(p_arrival, mix, rng):
    """Each patient's type drawn again with the shares of their arrival year."""
    year = np.minimum(p_arrival.astype(int), len(mix) - 1)
    u = rng.random(len(p_arrival))[:, None]
    return np.minimum((u > np.cumsum(mix[year], axis=1)).sum(axis=1), mix.shape[1] - 1)


def make_instance(params, seed):
    """Everything exogenous, drawn before any mechanism runs."""
    # one random stream per component, so changing one does not shift the others. Streams 4-9
    # were added later (nu per patient; yearly kidney supply; blood groups, cPRA, kidney blood groups
    # and the split of a sub-type with a test group): the first children of spawn() do not depend on
    # how many are spawned, so the other draws are the same as before they existed. Stream 10: yearly patient mix
    rng_p, rng_s, rng_r, rng_nu, rng_supply, rng_blood, rng_cpra, rng_kidney, rng_split, rng_mix = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(10)]
    types = params.patient_types
    split = types[0].health is not None      # compatibility on: the types are sub-types

    # patients
    p_arrival = poisson_times(params.lambda_p, params.horizon, rng_p)
    n = len(p_arrival)
    if split:
        # health type first, with the same stream and shares as without compatibility (same
        # patients and deadlines); blood group and cPRA then pick the sub-type
        health = list(dict.fromkeys(t.health for t in types))
        shares = [sum(t.share for t in types if t.health == h) for h in health]
        p_health = rng_p.choice(len(health), size=n, p=shares)
        if params.patient_share_sd > 0:     # yearly mix of the health types (rng_p draws kept, as with sd 0)
            p_health = redraw_by_year(p_arrival, yearly_shares(shares, params.patient_share_sd, params.horizon,
                                                               rng_mix), rng_mix)
        delta = np.array([next(t.delta for t in types if t.health == h) for h in health])[p_health]
    else:
        shares = [t.share for t in types]
        p_type = rng_p.choice(len(types), size=n, p=shares)
        if params.patient_share_sd > 0:     # yearly patient mix (rng_p draws kept, as with sd 0)
            p_type = redraw_by_year(p_arrival, yearly_shares(shares, params.patient_share_sd, params.horizon,
                                                             rng_mix), rng_mix)
        delta = np.array([types[j].delta for j in p_type])
    p_blood = rng_blood.choice(len(BLOOD_GROUPS), size=n, p=[params.patient_blood_groups[g] for g in BLOOD_GROUPS])
    p_cpra = draw_cpra(params.cpra_mixture, n, rng_cpra)
    if split:
        p_type = sub_type_of(types, health, p_health, p_blood, cpra_bin(p_cpra, params), rng_split)
    # nu per patient: Uniform(nu - nu_spread, nu + nu_spread) of the type; spread 0 (default) gives
    # exactly the type's nu. Utilities must stay in [0, 1]
    for t in types:
        assert 0 <= t.nu - t.nu_spread and t.nu + t.nu_spread <= 1, f"nu of type {t.name} outside [0, 1]"
    spread = np.array([types[j].nu_spread for j in p_type])
    p_nu = np.array([types[j].nu for j in p_type]) + spread * rng_nu.uniform(-1, 1, len(p_type))
    p_deadline = p_arrival + rng_p.exponential(1 / delta)

    # kidneys: two independent streams, merged in time order. With yearly variability the same
    # streams draw year by year (sd 0 keeps the constant-rate draws exactly)
    factor_safe = factor_risky = None
    if params.kidney_rate_sd > 0:
        factor_safe, factor_risky = supply_factors(params, rng_supply)
        safe = piecewise_poisson_times(params.lambda_s, factor_safe, params.horizon, rng_s)
        risky = piecewise_poisson_times(params.lambda_r, factor_risky, params.horizon, rng_r)
    else:
        safe = poisson_times(params.lambda_s, params.horizon, rng_s)
        risky = poisson_times(params.lambda_r, params.horizon, rng_r)
    k_arrival = np.concatenate([safe, risky])
    k_risky = np.concatenate([np.zeros(len(safe), bool), np.ones(len(risky), bool)])
    order = np.argsort(k_arrival)

    k_blood = rng_kidney.choice(len(BLOOD_GROUPS), size=len(order),
                                p=[params.kidney_blood_groups[g] for g in BLOOD_GROUPS])
    salt = int(rng_kidney.integers(2 ** 63))

    return Instance(p_arrival, p_type, p_nu, p_deadline, k_arrival[order], k_risky[order],
                    factor_safe, factor_risky, p_blood, p_cpra, k_blood, salt)


def sub_type_of(types, health, p_health, p_blood, p_bin, rng):
    """Index of each patient's sub-type, from her health type, blood group and cPRA bin. Sub-types
    with the same three (a small test group copied from a sub-type) share its patients in
    proportion to their shares."""
    keys = [(health.index(t.health), BLOOD_GROUPS.index(t.blood_group), t.cpra_bin) for t in types]
    p_type = np.full(len(p_health), -1)
    for key in dict.fromkeys(keys):
        members = [j for j, k in enumerate(keys) if k == key]
        rows = np.flatnonzero((p_health == key[0]) & (p_blood == key[1]) & (p_bin == key[2]))
        if len(members) == 1:
            p_type[rows] = members[0]
        else:
            share = np.array([types[j].share for j in members])
            p_type[rows] = rng.choice(members, size=len(rows), p=share / share.sum())
    assert (p_type >= 0).all(), "a patient matches no sub-type"
    return p_type


def kappa(d, eta):
    """Kidney quality after d rounds of offers."""
    return np.exp(-eta * d)