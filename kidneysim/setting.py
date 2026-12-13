"""Draw one instance: arrivals, types, nu, deadlines, kidneys. Step 2."""
from dataclasses import dataclass
from typing import Optional
import numpy as np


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


def yearly_patient_shares(params, rng):
    """Share of each patient type per calendar year (patient_share_sd > 0). Year y: shares proportional
    to share_j * exp(sd * z_jy - sd^2 / 2), z_jy standard normal, renormalised to sum to 1. The total
    arrival rate lambda_p stays fixed; only the mix of types moves from year to year."""
    n_years = int(np.ceil(params.horizon))
    base = np.array([t.share for t in params.patient_types], float)
    sd = params.patient_share_sd
    w = base * np.exp(sd * rng.standard_normal((n_years, len(base))) - sd ** 2 / 2)
    return w / w.sum(axis=1, keepdims=True)


def make_instance(params, seed):
    """Everything exogenous, drawn before any mechanism runs."""
    # one random stream per component, so changing one does not shift the others. The 4th
    # stream (nu per patient) was added later: the first three children of spawn() do not depend
    # on how many are spawned, so the other draws are the same as before it existed. The 5th (yearly
    # kidney supply) likewise: the factors are the same under every mechanism and policy. The 6th
    # (yearly patient mix) too
    rng_p, rng_s, rng_r, rng_nu, rng_supply, rng_mix = [np.random.default_rng(s)
                                                        for s in np.random.SeedSequence(seed).spawn(6)]
    types = params.patient_types

    # patients
    p_arrival = poisson_times(params.lambda_p, params.horizon, rng_p)
    shares = [t.share for t in types]
    p_type = rng_p.choice(len(types), size=len(p_arrival), p=shares)
    if params.patient_share_sd > 0:
        # yearly patient mix: each patient's type is redrawn with the shares of its arrival year
        # (rng_p is still used above, so the deadlines below come from the same draws as with sd 0)
        mix = yearly_patient_shares(params, rng_mix)
        year = np.minimum(p_arrival.astype(int), len(mix) - 1)
        u = rng_mix.random(len(p_arrival))[:, None]
        p_type = np.minimum((u > np.cumsum(mix[year], axis=1)).sum(axis=1), len(types) - 1)
    # nu per patient: Uniform(nu - nu_spread, nu + nu_spread) of the type; spread 0 (default) gives
    # exactly the type's nu. Utilities must stay in [0, 1]
    for t in types:
        assert 0 <= t.nu - t.nu_spread and t.nu + t.nu_spread <= 1, f"nu of type {t.name} outside [0, 1]"
    spread = np.array([types[j].nu_spread for j in p_type])
    p_nu = np.array([types[j].nu for j in p_type]) + spread * rng_nu.uniform(-1, 1, len(p_type))
    delta = np.array([types[j].delta for j in p_type])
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

    return Instance(p_arrival, p_type, p_nu, p_deadline,
                    k_arrival[order], k_risky[order], factor_safe, factor_risky)


def kappa(d, eta):
    """Kidney quality after d rounds of offers."""
    return np.exp(-eta * d)