"""Read the simulation parameters from YAML files."""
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
    batch_size: int          # patients offered a kidney per round (batch mechanism)
    screen_threshold: float  # predictor: offered first if P(accept) >= this
    decision_noise: float    # sd of the utility shock in learned patients' decisions
    policy: str
    patient_types: list


def load_config(path=None, base="configs/base.yaml"):
    """Load base.yaml, then overwrite it with the values in `path`."""
    with open(base) as f:
        values = yaml.safe_load(f)
    if path:
        with open(path) as f:
            values.update(yaml.safe_load(f))
    values["patient_types"] = [PatientType(**t) for t in values["patient_types"]]
    return Params(**values)
