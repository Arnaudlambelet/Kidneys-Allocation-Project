"""Mechanisms, picked by name from the YAML."""
from .fcfs import FCFS
from .batch import Batch
from .screening import Oracle, Predictor
from .fcfs_then_random import FCFSThenRandom
from .pi import Pi, PiLiteral

MECHANISMS = {"fcfs": FCFS, "batch": Batch, "oracle": Oracle, "predictor": Predictor,
              "fcfs_then_random": FCFSThenRandom, "pi": Pi, "pi_literal": PiLiteral}


def make_mechanism(params):
    return MECHANISMS[params.mechanism](params)
