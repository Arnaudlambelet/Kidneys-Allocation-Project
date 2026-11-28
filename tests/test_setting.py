"""Tests for setting.py. Step 2."""

import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance


def test_counts_match_rates():
    p = load_config("configs/level0.yaml")
    inst = make_instance(p, seed=1)
    T = p.horizon
    assert abs(len(inst.p_arrival) - p.lambda_p * T) < 4 * np.sqrt(p.lambda_p * T)
    assert abs((~inst.k_risky).sum() - p.lambda_s * T) < 4 * np.sqrt(p.lambda_s * T)
    assert abs(inst.k_risky.sum() - p.lambda_r * T) < 4 * np.sqrt(p.lambda_r * T)


def test_deadlines_have_mean_one_over_delta():
    p = load_config("configs/level0.yaml")
    inst = make_instance(p, seed=2)
    for j, t in enumerate(p.patient_types):
        stay = (inst.p_deadline - inst.p_arrival)[inst.p_type == j]
        assert abs(stay.mean() - 1 / t.delta) < 0.05 / t.delta


def test_same_seed_same_world():
    p = load_config()
    a, b = make_instance(p, seed=3), make_instance(p, seed=3)
    assert np.array_equal(a.p_deadline, b.p_deadline)
    assert np.array_equal(a.k_arrival, b.k_arrival)