"""Draw one instance: arrivals, types, nu, deadlines, kidneys. Step 2."""
from dataclasses import dataclass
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


def poisson_times(rate, horizon, rng):
    """Arrival times of a Poisson process with this rate on [0, horizon]."""
    n = rng.poisson(rate * horizon)
    return np.sort(rng.uniform(0, horizon, n))


def make_instance(params, seed):
    """Everything exogenous, drawn before any mechanism runs."""
    # one random stream per component, so changing one does not shift the others. The 4th
    # stream (nu per patient) was added later: the first three children of spawn() do not depend
    # on how many are spawned, so the other draws are the same as before it existed
    rng_p, rng_s, rng_r, rng_nu = [np.random.default_rng(s)
                                   for s in np.random.SeedSequence(seed).spawn(4)]
    types = params.patient_types

    # patients
    p_arrival = poisson_times(params.lambda_p, params.horizon, rng_p)
    shares = [t.share for t in types]
    p_type = rng_p.choice(len(types), size=len(p_arrival), p=shares)
    # nu per patient: Uniform(nu - nu_spread, nu + nu_spread) of the type; spread 0 (default) gives
    # exactly the type's nu. Utilities must stay in [0, 1]
    for t in types:
        assert 0 <= t.nu - t.nu_spread and t.nu + t.nu_spread <= 1, f"nu of type {t.name} outside [0, 1]"
    spread = np.array([types[j].nu_spread for j in p_type])
    p_nu = np.array([types[j].nu for j in p_type]) + spread * rng_nu.uniform(-1, 1, len(p_type))
    delta = np.array([types[j].delta for j in p_type])
    p_deadline = p_arrival + rng_p.exponential(1 / delta)

    # kidneys: two independent streams, merged in time order
    safe = poisson_times(params.lambda_s, params.horizon, rng_s)
    risky = poisson_times(params.lambda_r, params.horizon, rng_r)
    k_arrival = np.concatenate([safe, risky])
    k_risky = np.concatenate([np.zeros(len(safe), bool), np.ones(len(risky), bool)])
    order = np.argsort(k_arrival)

    return Instance(p_arrival, p_type, p_nu, p_deadline,
                    k_arrival[order], k_risky[order])


def kappa(d, eta):
    """Kidney quality after d rounds of offers."""
    return np.exp(-eta * d)