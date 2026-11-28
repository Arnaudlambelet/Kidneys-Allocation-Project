"""Mechanisms, picked by name from the YAML."""
from .fcfs import FCFS

MECHANISMS = {"fcfs": FCFS}


def make_mechanism(params):
    return MECHANISMS[params.mechanism](params)
