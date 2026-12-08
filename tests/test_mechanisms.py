"""Mechanisms (preliminary): batch and screening reduce to FCFS in the cases where they must."""
import numpy as np
from kidneysim.config import load_config, rescale
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.offers import available_offers


def run(p, mechanism_name, seed=0):
    """One level-1 world (200 patients/year) under a mechanism, fixed equilibrium-1 style rules."""
    p.mechanism = mechanism_name
    inst = make_instance(p, seed)
    return simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(seed))


def same(a, b):
    return all(np.array_equal(a[part][k], b[part][k]) for part in ("patients", "kidneys", "offers")
               for k in a[part])


def level1(policy="safe_only", unhealthy="accept_all"):
    p = rescale(load_config("configs/level1.yaml"), 200)
    p.policy, p.patient_types[1].policy = policy, unhealthy
    return p


def test_batch_of_one_is_fcfs():
    p = level1()
    p.batch_size = 1
    assert same(run(p, "fcfs"), run(p, "batch"))
    p.batch_size = 5
    assert not same(run(p, "fcfs"), run(p, "batch"))          # and k = 5 does change something


def test_screening_that_predicts_everyone_accepts_is_fcfs():
    # predictor before any training: no model, everybody predicted to accept -> FCFS order
    p = level1()
    assert same(run(p, "fcfs"), run(p, "predictor"))
    # oracle with patients who accept everything: everybody predicted to accept -> FCFS order
    p = level1("accept_all", None)
    assert same(run(p, "fcfs"), run(p, "oracle"))
    # with selective patients the oracle does reorder
    assert not same(run(level1(), "fcfs"), run(level1(), "oracle"))


def test_available_offers_in_a_batch():
    # one kidney, rounds of 3: positions 0-2 decline (round 0), position 4 wins in round 1;
    # position 5, asked in the same round but after the winner, could not have got it
    raw = {"offers": {"kidney": np.zeros(6, int), "patient": np.arange(6), "d": np.array([0, 0, 0, 1, 1, 1]),
                      "position": np.arange(6)},
           "kidneys": {"recipient": np.array([4])}}
    assert list(available_offers(raw)) == [True, True, True, True, True, False]
