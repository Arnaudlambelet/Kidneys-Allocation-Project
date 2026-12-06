"""Run the simulator on many parameter settings, to build the surrogate's data set.

One "configuration" = values for a few inputs (e.g. eps, s, r). For each one we:
  1. let the patients learn their decisions (train);
  2. freeze the learned policies and simulate a few new worlds (evaluation);
  3. record the outcomes AND what the patients learned to do.
One configuration = one row of the data set.
"""
import copy
from .config import load_config, rescale
from .mechanisms import make_mechanism
from .policies import make_policies
from .training import train, evaluate
from .metrics import aggregate

# a type "accepts risky kidneys" if it receives at least this share of them (1%):
# a few kidneys reaching a type by chance should not count as a strategy
ACCEPTS_MIN = 0.01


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
        else:
            setattr(p, name, float(value))
    return p


def base_params(sweep):
    """Params for the sweep: the level file, at the sweep's scale and horizon
    (rescale keeps s, r, eps and eta in paper units)."""
    p = rescale(load_config(sweep["base_config"]), sweep["scale"])
    p.horizon, p.warmup = float(sweep["horizon"]), float(sweep["warmup"])
    p.policy = sweep["policy"]
    return p


def measure(params, summaries):
    """Outcomes averaged over the evaluation worlds (summaries from training.evaluate).
    Every measure comes from metrics.summarize; this only picks and renames the ones the
    surrogate uses (names kept from the first sweep, so the saved CSVs stay valid)."""
    m = aggregate(summaries)["mean"]
    row = {"T_safe": m["wait_safe"], "T_risky": m["wait_risky"],
           "discard": m["discard_risky"], "discard_safe": m["discard_safe"],
           "welfare_all": m["welfare_all"], "kappa_risky": m["kappa_risky"],
           "cit_hours": m["cit_all"]}
    for t in params.patient_types:
        row[f"welfare_{t.name}"] = m[f"welfare_{t.name}"]
        # declines a risky kidney had accumulated when this type accepted it, in mass units
        row[f"tau_risky_{t.name}"] = m[f"rounds_{t.name}_risky"] / params.lambda_p
        # what the patients learned, read from the outcome (works for any policy):
        # share of risky kidneys this type received, and "accepts" if at least ACCEPTS_MIN
        row[f"risky_to_{t.name}"] = m[f"risky_to_{t.name}"]
        row[f"accepts_risky_{t.name}"] = float(m[f"risky_to_{t.name}"] >= ACCEPTS_MIN)
    return {k: float(v) for k, v in row.items()}


def run_config(sweep, x):
    """Train the patients for the inputs x, evaluate them frozen, return one row (a dict)."""
    p = apply_inputs(base_params(sweep), x)
    mech, policies = make_mechanism(p), make_policies(p)
    # same training and evaluation seeds for every configuration (common random numbers):
    # differences between rows then come from the inputs, not from luck
    history = train(p, mech, policies, rounds=sweep["train_rounds"], per_round=sweep["per_round"])
    summaries = evaluate(p, mech, policies, seeds=range(sweep["eval_seeds"]))

    row = dict(x)
    row.update(measure(p, summaries))
    row["train_rounds_used"] = len(history)
    return row
