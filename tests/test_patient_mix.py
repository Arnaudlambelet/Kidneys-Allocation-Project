"""Yearly variability of the patient mix (patient_share_sd)."""
import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance, yearly_patient_shares


def level1(**changes):
    p = load_config("configs/level1.yaml")
    for k, v in changes.items():
        setattr(p, k, v)
    return p


def unhealthy_share_per_year(inst, years):
    year = inst.p_arrival.astype(int)
    n = np.bincount(year, minlength=years)[:years]
    sick = np.bincount(year[inst.p_type == 1], minlength=years)[:years]
    return sick / n


def test_sd_zero_is_the_constant_mix():
    """patient_share_sd = 0 (default) draws exactly the same world as before the option existed."""
    a, b = make_instance(level1(), 3), make_instance(level1(patient_share_sd=0.0), 3)
    for f in ("p_arrival", "p_type", "p_nu", "p_deadline", "k_arrival", "k_risky"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f


def test_yearly_mix_varies_around_the_shares():
    """sd 0.3: arrivals and kidneys unchanged, the unhealthy share moves from year to year around 0.5."""
    flat = make_instance(level1(horizon=200.0), 4)
    var = make_instance(level1(horizon=200.0, patient_share_sd=0.3), 4)
    assert np.array_equal(flat.p_arrival, var.p_arrival)
    assert np.array_equal(flat.k_arrival, var.k_arrival) and np.array_equal(flat.k_risky, var.k_risky)
    s_flat, s_var = unhealthy_share_per_year(flat, 200), unhealthy_share_per_year(var, 200)
    print(f"\nunhealthy share per year: mean {s_var.mean():.3f}, sd {s_var.std():.3f} "
          f"(constant mix: sd {s_flat.std():.3f}), min {s_var.min():.2f}, max {s_var.max():.2f}")
    assert abs(s_var.mean() - 0.5) < 0.03
    assert s_var.std() > 3 * s_flat.std()


def test_shares_sum_to_one_and_follow_the_base_shares():
    p = level1(horizon=2000.0, patient_share_sd=0.3)
    p.patient_types[0].share, p.patient_types[1].share = 0.8, 0.2
    mix = yearly_patient_shares(p, np.random.default_rng(0))
    assert mix.shape == (2000, 2) and np.allclose(mix.sum(axis=1), 1)
    assert abs(mix[:, 1].mean() - 0.2) < 0.02


def test_reproducible():
    p = level1(patient_share_sd=0.3)
    assert np.array_equal(make_instance(p, 7).p_type, make_instance(p, 7).p_type)
