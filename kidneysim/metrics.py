"""What a run produced, measured after the warm-up. Used by the sweep (surrogate).

Conventions (see CLAUDE.md, section 4.7):
  - waits are measured per transplanted kidney arriving after the warm-up
    (kidney arrival - recipient arrival), not per patient, to avoid censoring bias;
  - welfare and shares are measured on "settled" patients: arrived after the warm-up
    and at least `margin` years before the horizon. The few still waiting at the end
    are left out (their final utility is unknown).
"""
import numpy as np
from .engine import WAITING, TRANSPLANTED, KIDNEY_TRANSPLANTED, EXPIRED


def settled_patients(inst, raw, params, margin=10.0):
    """Patients whose fate is known: arrived in (warm-up, horizon - margin), not censored."""
    late = (inst.p_arrival > params.warmup) & (inst.p_arrival < params.horizon - margin)
    return late & (raw["patients"]["status"] != WAITING)


def waits(inst, raw, params):
    """Mean wait before a safe and before a risky kidney (NaN if none was transplanted)."""
    k = raw["kidneys"]
    used = (inst.k_arrival > params.warmup) & (k["outcome"] == KIDNEY_TRANSPLANTED)
    w = inst.k_arrival[used] - inst.p_arrival[k["recipient"][used]]
    risky = inst.k_risky[used]
    t_safe = w[~risky].mean() if (~risky).any() else np.nan
    t_risky = w[risky].mean() if risky.any() else np.nan
    return t_safe, t_risky


def discard_rate(inst, raw, params, risky=True):
    """Share of risky (or safe) kidneys arriving after the warm-up that were NOT transplanted:
    expired (eps rounds of declines) or exhausted (every patient on the list declined it
    before eps was reached). Counting only "expired" misses the second case, which is
    common when eps is large or the list is short."""
    mine = (inst.k_arrival > params.warmup) & (inst.k_risky == risky)
    return (raw["kidneys"]["outcome"][mine] != KIDNEY_TRANSPLANTED).mean() if mine.any() else np.nan


def expired_rate(inst, raw, params, risky=True):
    """Share that reached the eps limit (the old, narrower definition of a discard)."""
    mine = (inst.k_arrival > params.warmup) & (inst.k_risky == risky)
    return (raw["kidneys"]["outcome"][mine] == EXPIRED).mean() if mine.any() else np.nan


def welfare(inst, raw, params, type_index=None):
    """Mean final utility of settled patients (of one type, or of everyone)."""
    mine = settled_patients(inst, raw, params)
    if type_index is not None:
        mine &= inst.p_type == type_index
    return raw["patients"]["utility"][mine].mean()


def share_transplanted(inst, raw, params, type_index):
    """Share of settled patients of this type who received a kidney."""
    mine = settled_patients(inst, raw, params) & (inst.p_type == type_index)
    return (raw["patients"]["status"][mine] == TRANSPLANTED).mean()


def accepted_kidneys(inst, raw, params, type_index=None, risky=None):
    """Transplanted kidneys arriving after the warm-up (optionally: to one type, of one organ type)."""
    k = raw["kidneys"]
    used = (inst.k_arrival > params.warmup) & (k["outcome"] == KIDNEY_TRANSPLANTED)
    if risky is not None:
        used &= inst.k_risky == risky
    if type_index is not None:
        # recipient is -1 for kidneys not transplanted; those are already excluded by `used`
        used &= inst.p_type[np.maximum(k["recipient"], 0)] == type_index
    return used


def rounds_to_accept(inst, raw, params, type_index=None, risky=None):
    """Mean number of declines (d) before a kidney was accepted (NaN if none)."""
    used = accepted_kidneys(inst, raw, params, type_index, risky)
    return raw["kidneys"]["rounds"][used].mean() if used.any() else np.nan


def mean_kappa(inst, raw, params, type_index=None, risky=None):
    """Mean quality multiplier kappa(d) of the transplanted kidneys (1 = fresh)."""
    used = accepted_kidneys(inst, raw, params, type_index, risky)
    return raw["kidneys"]["kappa"][used].mean() if used.any() else np.nan


def mean_cit(inst, raw, params):
    """Mean cold ischemia time (hours) of the transplanted kidneys."""
    used = accepted_kidneys(inst, raw, params)
    return raw["kidneys"]["cit"][used].mean() if used.any() else np.nan


def mean_wait(inst, raw, params):
    """Mean wait before a transplant, over every kidney transplanted after the warm-up."""
    used = accepted_kidneys(inst, raw, params)
    rec = raw["kidneys"]["recipient"][used]
    return float(np.mean(inst.k_arrival[used] - inst.p_arrival[rec])) if used.any() else np.nan
