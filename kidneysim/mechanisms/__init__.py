"""Mechanisms, picked by name from the YAML."""
from .fcfs import FCFS
from .batch import Batch
from .screening import Oracle, Predictor

MECHANISMS = {"fcfs": FCFS, "batch": Batch, "oracle": Oracle, "predictor": Predictor}


def make_mechanism(params):
    return MECHANISMS[params.mechanism](params)
