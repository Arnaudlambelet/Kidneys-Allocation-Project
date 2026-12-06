"""Run the simulator on many parameter settings, to build the surrogate's data set.

One "configuration" = values for a few inputs (e.g. eps, s, r). For each one we:
  1. let the patients learn their decisions (train);
  2. freeze the learned policies and simulate a few new worlds (evaluation);
  3. record the outcomes AND what the patients learned to do.
One configuration = one row of the data set.
"""
import copy
import numpy as np
from .config import load_config
from .setting import make_instance
from .engine import simulate
from .mechanisms import make_mechanism
from .policies import make_policies
from .training import train
from . import metrics


def latin_hypercube(n, bounds, rng):
    """n points in the box `bounds` = {name: (low, high)}, one per slice of each axis.
    Covers the space more evenly than plain uniform draws."""
    points = {}
    for name, (low, high) in bounds.items():
        slices = (rng.permutation(n) + rng.random(n)) / n     # one point per slice of [0, 1]
        points[name] = low + slices * (high - low)
    return [{name: points[name][i] for name in bounds} for i in range(n)]


def apply_inputs(params, x):
    """Copy of params with the inputs x set. Paper quantities are converted to our scale:
    s, r = kidneys per patient; eps = AJQ mass of declines -> rounds;
    eta = quality lost per unit MASS of declines (Segura) -> per round, eta / lambda_p.
    Other keys are Params fields set as they are."""
    p = copy.deepcopy(params)
    for name, value in x.items():
        if name == "s":
            p.lambda_s = value * p.lambda_p
        elif name == "r":
            p.lambda_r = value * p.lambda_p
        elif name == "eps":
            p.expiry_rounds = max(1, int(round(value * p.lambda_p)))
        elif name == "eta":
            p.eta = float(value) / p.lambda_p
        elif name == "k":                           # batch size: a whole number of patients
            p.batch_size = max(1, int(round(value)))
        else:
            setattr(p, name, float(value))
    return p


def base_params(sweep):
    """Params for the sweep: the level file, at the sweep's scale and horizon."""
    p = load_config(sweep["base_config"])
    # keep s, r, eps and eta per patient (paper units) when changing the number of patients per year
    s, r = p.lambda_s / p.lambda_p, p.lambda_r / p.lambda_p
    eps, eta = p.expiry_rounds / p.lambda_p, p.eta * p.lambda_p
    p.lambda_p = sweep["scale"]
    p.lambda_s, p.lambda_r = s * p.lambda_p, r * p.lambda_p
    p.expiry_rounds = int(round(eps * p.lambda_p))
    p.eta = eta / p.lambda_p
    p.horizon, p.warmup = float(sweep["horizon"]), float(sweep["warmup"])
    p.policy = sweep["policy"]
    p.mechanism = sweep.get("mechanism", p.mechanism)
    return p


def measure(params, batch):
    """Outcomes averaged over the evaluation worlds. batch = list of (instance, raw)."""
    rows = []
    for inst, raw in batch:
        t_safe, t_risky = metrics.waits(inst, raw, params)
        row = {"T_safe": t_safe, "T_risky": t_risky,
               "discard": metrics.discard_rate(inst, raw, params),
               "expired": metrics.expired_rate(inst, raw, params),
               "discard_safe": metrics.discard_rate(inst, raw, params, risky=False),
               "welfare_all": metrics.welfare(inst, raw, params),
               "kappa_risky": metrics.mean_kappa(inst, raw, params, risky=True),
               "cit_hours": metrics.mean_cit(inst, raw, params)}
        for j, t in enumerate(params.patient_types):
            row[f"welfare_{t.name}"] = metrics.welfare(inst, raw, params, j)
            # declines a risky kidney had accumulated when this type accepted it, in mass units
            row[f"tau_risky_{t.name}"] = metrics.rounds_to_accept(inst, raw, params, j, risky=True) / params.lambda_p
        rows.append(row)
    out = {}
    for key in rows[0]:
        values = np.array([r[key] for r in rows], dtype=float)
        out[key] = float(np.nanmean(values)) if not np.isnan(values).all() else np.nan
    return out


def run_config(sweep, x):
    """Train the patients for the inputs x, evaluate them frozen, return one row (a dict)."""
    p = apply_inputs(base_params(sweep), x)
    policies = make_policies(p)
    mech = make_mechanism(p, policies)
    # same training and evaluation seeds for every configuration (common random numbers):
    # differences between rows then come from the inputs, not from luck
    history = train(p, mech, policies, rounds=sweep["train_rounds"], per_round=sweep["per_round"])
    batch = []
    for s in range(sweep["eval_seeds"]):
        inst = make_instance(p, s)
        batch.append((inst, simulate(p, inst, mech, policies, np.random.default_rng(s),
                                     record_offers=False)))

    row = dict(x)
    if "k" in x:
        row["k"] = p.batch_size                    # the whole number actually used
    row.update(measure(p, batch))
    # what the patients learned: accept a risky kidney if wait < threshold (0 = never)
    for t, pol in zip(p.patient_types, policies):
        thr = pol.threshold() if hasattr(pol, "threshold") else np.nan
        row[f"accepts_risky_{t.name}"] = float(thr > 0)
    row["train_rounds_used"] = len(history)
    return row
