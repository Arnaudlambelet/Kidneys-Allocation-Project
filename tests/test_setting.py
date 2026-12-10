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

def test_default_nu_gives_the_same_worlds_as_before_nu_per_patient():
    """Numbers recorded with the code before the 4th random stream (nu per patient) existed."""
    from kidneysim.config import rescale
    from kidneysim.engine import simulate
    from kidneysim.mechanisms import make_mechanism
    from kidneysim.policies import make_policies
    p = rescale(load_config("configs/level0_eq1.yaml"), 100)
    p.horizon, p.warmup = 20.0, 5.0
    recorded = {0: (2094, 21115.988296583564, 29737.767880021893, 1050.4, 1064, 1647, 16512.65375742303, 832,
                    1289.7999999999997, 22543.302659323002, 44),
                7: (2042, 20500.41079972718, 29620.440178054847, 1023.4000000000001, 1033, 1609, 15936.484605711474,
                    811, 1244.6, 21919.631439882236, 71)}
    for s, expected in recorded.items():
        inst = make_instance(p, s)
        raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(s), record_offers=False)
        now = (len(inst.p_arrival), inst.p_arrival.sum(), inst.p_deadline.sum(), inst.p_nu.sum(), int(inst.p_type.sum()),
               len(inst.k_arrival), inst.k_arrival.sum(), int(inst.k_risky.sum()), raw["patients"]["utility"].sum(),
               raw["patients"]["end"].sum(), int(raw["kidneys"]["outcome"].sum()))
        print(f"\nseed {s}: {now}")
        assert now == expected                     # exactly, not approximately
        assert set(inst.p_nu) == {0.4, 0.6}


def test_nu_per_patient_is_uniform_and_changes_nothing_else():
    p = load_config("configs/level0.yaml")
    q = load_config("configs/level0.yaml")
    q.patient_types[0].nu_spread, q.patient_types[1].nu_spread = 0.3, 0.4
    a, b = make_instance(p, 3), make_instance(q, 3)
    for field in ["p_arrival", "p_type", "p_deadline", "k_arrival", "k_risky"]:
        assert np.array_equal(getattr(a, field), getattr(b, field))
    for j, (lo, hi) in enumerate([(0.1, 0.7), (0.2, 1.0)]):
        nu = b.p_nu[b.p_type == j]
        print(f"\ntype {j}: nu in [{nu.min():.3f}, {nu.max():.3f}], mean {nu.mean():.4f} (theory {(lo + hi) / 2}), "
              f"sd {nu.std():.4f} (theory {(hi - lo) / np.sqrt(12):.4f})")
        assert lo <= nu.min() and nu.max() <= hi
        assert abs(nu.mean() - (lo + hi) / 2) < 0.01 and abs(nu.std() - (hi - lo) / np.sqrt(12)) < 0.01
