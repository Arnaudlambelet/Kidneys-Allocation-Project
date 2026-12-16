"""Read the simulation parameters from YAML files."""
import copy
import math
from dataclasses import dataclass, field
from typing import Optional
import yaml
from . import compatibility


@dataclass
class PatientType:
    name: str
    share: float   # fraction of arriving patients
    delta: float   # departure rate per year (death or too sick)
    nu: float      # value of a risky kidney (a safe one is worth 1)
    policy: Optional[str] = None   # optional: overrides the default policy for this type
    nu_spread: float = 0.0         # optional: nu drawn per patient, Uniform(nu - nu_spread, nu + nu_spread)
    # set only on the sub-types made when compatibility is on (compatibility.sub_types)
    health: Optional[str] = None        # the health type it was split from
    blood_group: Optional[str] = None   # O, A, B or AB
    cpra_bin: Optional[int] = None      # 0: cPRA < cpra_sensitized, 1: >= it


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
    explorers_from: str = "usual_wait"   # explorers stop following the rule at the usual acceptance
                                         # wait ("usual_wait") or from their arrival ("arrival")
    qlearning_target: str = "greedy_path"   # qlearning: "greedy_path" (Q(lambda=1)) or "best_response"
    decision_noise: float = 0.0    # sigma: accept iff value + N(0, sigma^2) >= value of waiting
    random_declines: float = 0.0   # qlearning, training: P(decline an offer at random) in the first round
    random_declines_decay: float = 0.7   # that probability is multiplied by this after every round
    cit_per_round_by_mechanism: dict = field(default_factory=dict)   # hours per round, by mechanism
    cit_max: Optional[float] = None                # hours; if set, expiry_rounds is derived from it
    quality_loss_per_hour: Optional[float] = None  # if set, eta is derived from it
    scaling: str = "AJQ"                           # what rescale keeps: "AJQ" or "CIT"
    settle: float = 10.0                           # welfare counts patients arriving before horizon - settle
    bandit_arms: list = field(default_factory=lambda: [0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, float("inf")])
    bandit_algorithm: str = "hedge"     # "hedge" or "exp3"
    bandit_learning_rate: float = 5.0
    bandit_exploration: float = 0.05    # exp3's uniform share
    bandit_never_share: float = 0.01    # share of each type always on the "never" arm
    batch_size: int = 1                 # patients offered a kidney at once
    screen_threshold: float = 0.5       # predictor: offered first if P(accept) >= this
    screening_explore: float = 0.05     # screening, training only: share of kidneys offered FCFS
    fcfs_share: float = 1.0             # fcfs_then_random: share of the offer budget in FCFS order
    random_batch_size: int = 1          # fcfs_then_random: patients asked per round in the random part
    kidney_rate_sd: float = 0.0         # sd of the log of the yearly kidney-supply factor (0 = constant rates)
    kidney_rate_mode: str = "independent"   # independent (safe and risky factors) or mix (total fixed)
    kidney_rate_ar: float = 0.0         # AR(1) correlation of the factors between consecutive years
    patient_share_sd: float = 0.0       # sd of the log of each patient type's yearly share factor (0 = constant mix)
    abo_rule: str = "off"               # compatibility: off, identical or compatible (compatibility.py)
    permissible_for_highly_sensitized: bool = False   # identical: cPRA >= 0.98 may get any compatible kidney
    crossmatch: bool = False            # a pair also needs a negative crossmatch (draw > patient's cPRA)
    patient_blood_groups: dict = field(default_factory=lambda: {"O": 0.55, "A": 0.27, "B": 0.16, "AB": 0.02})
    kidney_blood_groups: dict = field(default_factory=lambda: {"O": 0.45, "A": 0.36, "B": 0.14, "AB": 0.05})
    cpra_mixture: list = field(default_factory=lambda: [[0.0, 0.0, 0.60], [0.01, 0.20, 0.105], [0.20, 0.80, 0.19],
                                                        [0.80, 0.98, 0.05], [0.98, 0.995, 0.055]])
    cpra_sensitized: float = 0.8        # learners' cPRA bins: below / from this value


def load_config(path=None, base="configs/base.yaml"):
    """Load base.yaml, then overwrite it with the values in `path`.
    Kidney supply is given per arriving patient (safe_per_patient = s, risky_per_patient = r, AJQ's
    notation) or per year (lambda_s, lambda_r); the rates per year are derived here.
    Expiry and deterioration can be given in rounds (expiry_rounds, eta) or in hours of cold
    ischemia (cit_max, quality_loss_per_hour), converted here with the hours per round of the
    mechanism; a file giving both for the same quantity is refused."""
    with open(base, encoding="utf-8") as f:
        values = yaml.safe_load(f)
    level = {}
    if path:
        with open(path, encoding="utf-8") as f:
            level = yaml.safe_load(f)
        values.update(level)    # a level file only lists what it changes
    for per_patient, per_year in [("safe_per_patient", "lambda_s"), ("risky_per_patient", "lambda_r")]:
        if per_patient in level and per_year in level:
            raise ValueError(f"{path} sets both {per_year} and {per_patient}: give one of them")
        fraction = values.pop(per_patient)
        if per_year not in level:     # per patient: the rate follows lambda_p
            values[per_year] = fraction * values["lambda_p"]
    for hours, rounds in [("cit_max", "expiry_rounds"), ("quality_loss_per_hour", "eta")]:
        if level.get(hours) is not None and rounds in level:
            raise ValueError(f"{path} sets both {rounds} and {hours}: give one of them")
    # hours per round of this mechanism (a batch round can take longer than one offer)
    hours_per_round = values["cit_per_round_by_mechanism"].get(values["mechanism"], values["cit_per_round"])
    values["cit_per_round"] = hours_per_round
    if values["cit_max"] is not None:
        # the kidney is still offered while its CIT is <= cit_max (tiny margin for rounding)
        values["expiry_rounds"] = math.floor((values["cit_max"] - values["cit_base"]) / hours_per_round + 1e-9)
    if values["quality_loss_per_hour"] is not None:
        values["eta"] = values["quality_loss_per_hour"] * hours_per_round
    values["patient_types"] = [PatientType(**t) for t in values["patient_types"]]
    if values.get("abo_rule") is False:     # YAML reads an unquoted off as False
        values["abo_rule"] = "off"
    # with compatibility on, learners, checks and metrics work per sub-type
    return compatibility.configure(Params(**values))


def rescale(params, lambda_p, scaling=None):
    """Copy of params with lambda_p patients/year. s = lambda_s / lambda_p and r = lambda_r / lambda_p
    are always kept. scaling (default params.scaling):
      "AJQ": epsilon = expiry_rounds / lambda_p and eta * lambda_p (per mass of patients) are kept,
             the fluid-limit scaling of the papers (levels 0-1, theory checks);
      "CIT": expiry_rounds and eta per round are kept: a round takes the same hours whatever the
             size of the list, so a thicker list gets relatively fewer offers per kidney."""
    scaling = scaling or params.scaling
    if scaling not in ("AJQ", "CIT"):
        raise ValueError(f"unknown scaling {scaling!r}: use 'AJQ' or 'CIT'")
    new = copy.deepcopy(params)
    f = lambda_p / params.lambda_p
    new.lambda_p = lambda_p
    new.lambda_s, new.lambda_r = params.lambda_s * f, params.lambda_r * f
    if scaling == "AJQ":
        new.expiry_rounds = round(params.expiry_rounds * f)
        new.eta = params.eta / f
    return new
