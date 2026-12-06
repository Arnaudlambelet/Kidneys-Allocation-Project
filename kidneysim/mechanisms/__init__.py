"""Mechanisms, picked by name from the YAML."""
from .fcfs import FCFS
from .batch import Batch
from .screening import Oracle, Predictor

MECHANISMS = {"fcfs": FCFS, "batch": Batch, "oracle": Oracle, "predictor": Predictor}


def make_mechanism(params, policies=None):
    """policies: only the oracle uses them (it asks each patient's rule in advance)."""
    mech = MECHANISMS[params.mechanism](params)
    if getattr(mech, "wants_policies", False):
        mech.policies = policies
    return mech
