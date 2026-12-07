"""Read the simulation parameters from YAML files."""
import copy
from dataclasses import dataclass
from typing import Optional
import yaml


@dataclass
class PatientType:
    name: str
    share: float   # fraction of arriving patients
    delta: float   # departure rate per year (death or too sick)
    nu: float      # value of a risky kidney (a safe one is worth 1)
    policy: Optional[str] = None   # optional: overrides the default policy for this type


@dataclass
class Params:
    seed: int
    horizon: float
    warmup: float
    lambda_p: float
    lambda_s: float
    lambda_r: float
    expiry_rounds: int
    eta: float
    cit_base: float
    cit_per_round: float
    mechanism: str
    policy: str
    patient_types: list
    explorers: float = 0.0   # share of explorers among learning patients (training only)
    explorers_decay: float = 0.8   # their share is multiplied by this after every round


def load_config(path=None, base="configs/base.yaml"):
    """Load base.yaml, then overwrite it with the values in `path`."""
    with open(base) as f:
        values = yaml.safe_load(f)
    if path:
        with open(path) as f:
            values.update(yaml.safe_load(f))    #updates the base value when metionned in path
    values["patient_types"] = [PatientType(**t) for t in values["patient_types"]]
    return Params(**values)


def rescale(params, lambda_p):
    """Copy of params with lambda_p patients/year and the same model in AJQ units:
    s = lambda_s / lambda_p, r = lambda_r / lambda_p, epsilon = expiry_rounds / lambda_p
    and eta * lambda_p (quality lost per mass of patients) are kept."""
    new = copy.deepcopy(params)
    f = lambda_p / params.lambda_p
    new.lambda_p = lambda_p
    new.lambda_s, new.lambda_r = params.lambda_s * f, params.lambda_r * f
    new.expiry_rounds = round(params.expiry_rounds * f)
    new.eta = params.eta / f
    return new
