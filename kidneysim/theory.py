"""Theoretical predictions the simulation is checked against.

AJQ = Ashlagi, Jagadeesan & Qian (2025), "Congested waiting lists and organ allocation":
fluid-limit (very large list) waiting times and welfare under FCFS.
Segura = "Organ allocation mechanisms and the strategic rejection of donated kidneys":
with deterioration, where on the list a patient stops declining risky kidneys.
"""
import numpy as np
from scipy.optimize import brentq


def fcfs_wait(patient_types, supply):
    """Waiting time T at which the patients still on an FCFS list equal the kidney supply,
    when everybody accepts the kidneys counted in `supply` (kidneys per arriving patient):
    sum over types of share * exp(-delta T) = supply (AJQ, fluid limit).
    One type: T = ln(share / supply) / delta. If the supply covers every arriving patient
    (supply >= sum of shares) there is no queue in the fluid limit: T = 0."""
    if sum(t.share for t in patient_types) <= supply:
        return 0.0
    return brentq(lambda T: sum(t.share * np.exp(-t.delta * T) for t in patient_types) - supply,
                  0, 100)


def level0_fluid_values(params):
    """AJQ Example 1 (two types, FCFS, no deterioration) in the fluid limit, for the three
    strategy profiles we simulate. Keys are measure names of kidneysim/metrics.py.
      accept_all: everybody accepts every kidney
      eq1:        healthy accept safe kidneys only, unhealthy accept both (uncongested)
      eq2:        everybody accepts safe kidneys only (congested, every risky kidney expires)"""
    healthy, unhealthy = params.patient_types
    s = params.lambda_s / params.lambda_p
    r = params.lambda_r / params.lambda_p

    def values(t_safe, t_risky, discard, t_healthy, t_unhealthy, value_healthy, value_unhealthy):
        share_healthy = np.exp(-healthy.delta * t_healthy)       # still on the list when served
        share_unhealthy = np.exp(-unhealthy.delta * t_unhealthy)
        return {"wait_safe": t_safe, "wait_risky": t_risky, "discard_risky": discard,
                "share_transplanted_healthy": share_healthy,
                "share_transplanted_unhealthy": share_unhealthy,
                # welfare = share transplanted x utility of the kidney received
                "welfare_healthy": share_healthy * value_healthy,
                "welfare_unhealthy": share_unhealthy * value_unhealthy}

    t_all = fcfs_wait(params.patient_types, s + r)
    t_safe_only = fcfs_wait(params.patient_types, s)
    # eq1: risky kidneys feed the unhealthy alone, safe kidneys the healthy alone
    t_risky_eq1 = fcfs_wait([unhealthy], r)
    t_safe_eq1 = fcfs_wait([healthy], s)
    mixed = lambda nu: (s + r * nu) / (s + r)       # mean utility when accepting everything
    return {
        "accept_all": values(t_all, t_all, 0.0, t_all, t_all, mixed(healthy.nu), mixed(unhealthy.nu)),
        "eq1": values(t_safe_eq1, t_risky_eq1, 0.0, t_safe_eq1, t_risky_eq1, 1.0, unhealthy.nu),
        "eq2": values(t_safe_only, np.nan, 1.0, t_safe_only, t_safe_only, 1.0, 1.0),
    }


def level0_profile(summary):
    """Which AJQ Example 1 profile a simulated level-0 cell plays, from what happened to risky kidneys
    (measures of metrics.summarize, mean over evaluation worlds):
      eq2:        most risky kidneys are discarded (everybody refuses them);
      eq1:        risky kidneys are used and go to the unhealthy (healthy get under 5% of them);
      accept_all: risky kidneys are used and the healthy get at least 5% of them."""
    if summary["discard_risky"] > 0.5:
        return "eq2"
    return "eq1" if summary["risky_to_healthy"] < 0.05 else "accept_all"


def stopping_position(patients_per_bin, bin_width, eta, delta, expiry_rounds=np.inf):
    """Segura's optimal stopping position on the risky route, on our discrete waiting grid.

    A kidney reaching waiting time t has been declined by every patient who waited longer.
    Waiting one more bin moves the patient past the patients_per_bin[b] patients of that bin,
    so the kidney she can get improves by a factor exp(eta * patients_per_bin[b]), while she
    leaves the list with probability 1 - exp(-delta * bin_width). She stops declining at the
    first bin where waiting no longer pays:
        eta * patients_per_bin[b] <= delta * bin_width      (Segura: k'/k <= delta)
    Risky kidneys only reach waiting times with fewer than expiry_rounds patients ahead, so
    she accepts at the later of the two positions. eta is per round of declines.
    Returns the waiting time (left edge of the bin), or inf if she never stops."""
    patients_per_bin = np.asarray(patients_per_bin, float)
    waits = bin_width * np.arange(len(patients_per_bin))
    stop = np.flatnonzero(eta * patients_per_bin <= delta * bin_width)
    # patients ahead of the start of bin b = patients in bins b, b+1, ...
    ahead = np.cumsum(patients_per_bin[::-1])[::-1]
    reached = np.flatnonzero(ahead < expiry_rounds)
    if len(stop) == 0 or len(reached) == 0:
        return np.inf
    return max(waits[stop[0]], waits[reached[0]])
