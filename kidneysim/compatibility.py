"""Blood-group (ABO) and crossmatch compatibility between kidneys and patients.

Every instance draws a blood group per patient and per kidney and a cPRA per patient (setting.py,
their own random streams), whether compatibility is used or not. params.abo_rule says which kidneys
a patient may be offered:
  off         every patient, every kidney (the model without compatibility)
  identical   same blood group only (Eurotransplant since 2010, mostly the US); with
              permissible_for_highly_sensitized, a patient with cPRA >= 0.98 may also receive any
              biologically compatible kidney
  compatible  any biologically compatible pair (counterfactual)
crossmatch: the pair also needs a negative crossmatch: a fixed uniform draw per (kidney, patient)
must exceed the patient's cPRA (the share of donors she has antibodies against). The draw is a
hash of the pair and of the world, never a random stream, so it is the same under every policy
and mechanism and comparisons stay paired.

The engine removes the ineligible patients from the waiting list before the mechanism orders it:
an incompatible patient is never offered the kidney (no decline, no deterioration, no CIT).

With compatibility on, the patient types of the YAML (health types) are split into sub-types,
health type x blood group x cPRA bin (< 0.8, >= 0.8), so that each learner, Bellman check and
small-group test is about patients who face the same offers.
"""
import copy
import dataclasses
import numpy as np

BLOOD_GROUPS = ["O", "A", "B", "AB"]
# BIOLOGICAL[k, p]: a kidney of blood group k can go to a patient of blood group p
# (O -> O, A, B, AB; A -> A, AB; B -> B, AB; AB -> AB)
BIOLOGICAL = np.array([[1, 1, 1, 1],
                       [0, 1, 0, 1],
                       [0, 0, 1, 1],
                       [0, 0, 0, 1]], bool)
HIGHLY_SENSITIZED = 0.98     # cPRA from which permissible_for_highly_sensitized applies
CPRA_BINS = [("0", 0.0, 0.0), ("1-20", 0.0, 0.2), ("20-80", 0.2, 0.8), ("80-98", 0.8, 0.98),
             ("98-100", 0.98, 1.0)]      # reporting bins (in %): exactly 0, then (low, high]


def is_on(params):
    """Does compatibility restrict any offer?"""
    return params.abo_rule != "off" or params.crossmatch


def check(params):
    """Refuse settings that do not make sense."""
    if params.abo_rule not in ("off", "identical", "compatible"):
        raise ValueError(f"unknown abo_rule {params.abo_rule!r}: use off, identical or compatible")
    if params.permissible_for_highly_sensitized and params.abo_rule != "identical":
        raise ValueError("permissible_for_highly_sensitized only applies with abo_rule identical")
    for name in ("patient_blood_groups", "kidney_blood_groups"):
        shares = getattr(params, name)
        if sorted(shares) != sorted(BLOOD_GROUPS) or not np.isclose(sum(shares.values()), 1):
            raise ValueError(f"{name} must give a share to each of {BLOOD_GROUPS}, summing to 1")
    if not np.isclose(sum(c[2] for c in params.cpra_mixture), 1):
        raise ValueError("the probabilities of cpra_mixture must sum to 1")


def configure(params, **settings):
    """Copy of params with these settings (abo_rule, crossmatch, ...), checked, its health types
    split into sub-types when compatibility is on (load_config does the same for a YAML file)."""
    params = copy.deepcopy(params)
    for key, value in settings.items():
        if not hasattr(params, key):
            raise ValueError(f"unknown parameter {key}")
        setattr(params, key, value)
    check(params)
    if is_on(params) and params.patient_types[0].health is None:
        params.patient_types = sub_types(params)
    return params


def sensitized_share(params):
    """Probability that a patient's cPRA is >= params.cpra_sensitized (the learners' bin)."""
    total = 0.0
    for low, high, prob in params.cpra_mixture:
        if high > low:
            total += prob * np.clip((high - max(low, params.cpra_sensitized)) / (high - low), 0, 1)
        else:
            total += prob * (low >= params.cpra_sensitized)
    return total


def sub_types(params):
    """The health types of the YAML split into health type x blood group x cPRA bin
    (0: cPRA < cpra_sensitized, 1: >= it), health type first. Each keeps its delta, nu, nu spread
    and policy; share = health share x blood-group share x bin probability."""
    high = sensitized_share(params)
    out = []
    for t in params.patient_types:
        for g in BLOOD_GROUPS:
            for b, prob in [(0, 1 - high), (1, high)]:
                name = f"{t.name}_{g}" + ("_sensitized" if b else "")
                out.append(dataclasses.replace(t, name=name, share=t.share * params.patient_blood_groups[g] * prob,
                                               health=t.name, blood_group=g, cpra_bin=b))
    return out


def typical_cpra(params, b):
    """Mean cPRA of the patients in the learners' bin b (0: below cpra_sensitized, 1: from it)."""
    lo, hi = (0.0, params.cpra_sensitized) if b == 0 else (params.cpra_sensitized, 1.0)
    mass, total = 0.0, 0.0
    for low, high, prob in params.cpra_mixture:
        if high == low:
            inside = prob * (lo <= low < hi or (b == 1 and low == hi))
            mass, total = mass + inside, total + inside * low
        else:
            a, z = max(low, lo), min(high, hi)
            if z > a:
                w = prob * (z - a) / (high - low)
                mass, total = mass + w, total + w * (a + z) / 2
    return total / mass if mass else (lo + hi) / 2


def draw_cpra(mixture, n, rng):
    """n cPRA values from the mixture [(low, high, probability), ...]: uniform on [low, high)
    (exactly low when low == high)."""
    probs = np.array([c[2] for c in mixture], float)
    part = rng.choice(len(mixture), size=n, p=probs / probs.sum())
    low = np.array([c[0] for c in mixture], float)[part]
    high = np.array([c[1] for c in mixture], float)[part]
    return low + (high - low) * rng.random(n)


def cpra_bin(cpra, params):
    """The learners' cPRA bin: 0 below params.cpra_sensitized, 1 from it."""
    return (np.asarray(cpra) >= params.cpra_sensitized).astype(int)


def report_bin(cpra):
    """Index in CPRA_BINS of each cPRA (0 exactly, then (low, high])."""
    return np.where(np.asarray(cpra) <= 0, 0, np.searchsorted([0.2, 0.8, 0.98], cpra, side="right") + 1)


def crossmatch_draw(kidney, patients, salt):
    """Fixed uniform [0, 1) per (kidney, patient) of a world: a hash of the pair mixed with the
    world's salt (the pair key of fcfs_then_random hashed again, so the two are unrelated)."""
    from .mechanisms.fcfs_then_random import pair_key     # here: the mechanisms import this module
    key = pair_key(0, pair_key(kidney, patients) ^ np.uint64(salt))
    return (key >> np.uint64(11)).astype(float) / 2.0 ** 53


def eligible(kidney, patients, inst, params):
    """Bool mask over `patients`: may this kidney be offered to them?"""
    patients = np.asarray(patients)
    ok = np.ones(len(patients), bool)
    if params.abo_rule != "off":
        k, p = inst.k_blood[kidney], inst.p_blood[patients]
        if params.abo_rule == "identical":
            ok = p == k
            if params.permissible_for_highly_sensitized:
                ok |= BIOLOGICAL[k, p] & (inst.p_cpra[patients] >= HIGHLY_SENSITIZED)
        else:
            ok = BIOLOGICAL[k, p]
    if params.crossmatch:
        ok &= crossmatch_draw(kidney, patients, inst.crossmatch_salt) > inst.p_cpra[patients]
    return ok


def type_fields(params, j, n):
    """The obs fields of patient_fields for n rows of a typical patient of type j (probe grids)."""
    t = params.patient_types[j]
    if not is_on(params):
        return {}
    return {"blood_group": np.full(n, BLOOD_GROUPS.index(t.blood_group)),
            "cpra": np.full(n, typical_cpra(params, t.cpra_bin))}


def patient_fields(inst, patients, params):
    """Extra obs fields for the patients asked (empty when compatibility is off, so the offers
    log is unchanged): blood group (index in BLOOD_GROUPS) and cPRA."""
    if not is_on(params):
        return {}
    return {"blood_group": inst.p_blood[patients], "cpra": inst.p_cpra[patients]}
