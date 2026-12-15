"""Yearly variability of the kidney supply (kidney_rate_sd, kidney_rate_mode, kidney_rate_ar)."""
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.metrics import by_year, summarize
from kidneysim.output import make_tables
from kidneysim.policies import make_policies
from kidneysim.setting import make_instance, yearly_factors
from kidneysim.training import train, evaluate

# recorded with the code before the yearly supply existed (commit a055e95): level 1 at 200 patients/year,
# 30 years (15 warm-up), 3 training rounds of 1 world, evaluation seeds 0 and 1; per seed welfare healthy,
# welfare unhealthy, risky discarded, T_safe
RECORDED = {
    ("fcfs", "wait_table"): (0.798113207547, 0.288403082684, 0.324979789814, 1.669104627256,
                          0.631274131274, 0.225296442688, 1.0, 3.012484529256),
    ("fcfs", "bandit"): (0.607547169811, 0.53601532567, 0.0, 0.7445033188,
                         0.620463320463, 0.548221343874, 0.0, 0.693956654951),
    ("batch", "wait_table"): (0.794339622642, 0.452744677141, 0.0, 1.761444984206,
                           0.762548262548, 0.45177926316, 0.0, 1.630298741978),
    ("pi", "wait_table"): (0.788679245283, 0.489404890979, 0.000808407437, 1.820181656568,
                        0.762548262548, 0.478555046205, 0.0, 1.609664821367),
    ("fcfs_then_random", "wait_table"): (0.769811320755, 0.471957971293, 0.013742926435, 1.955813240788,
                                      0.72972972973, 0.474640958824, 0.002561912895, 1.962897334308),
}
EXTRA = {"batch": {"batch_size": 10}, "fcfs_then_random": {"fcfs_share": 0.1}}


def small_level1(**changes):
    """level1.yaml at 200 patients/year over 30 years, with these parameters changed."""
    p = rescale(load_config("configs/level1.yaml"), 200)
    p.horizon, p.warmup = 30.0, 15.0
    for k, v in changes.items():
        setattr(p, k, v)
    return p


def test_sd_zero_reproduces_the_outputs_before_the_yearly_supply():
    for (mech, policy), expected in RECORDED.items():
        p = small_level1(mechanism=mech, policy=policy, **EXTRA.get(mech, {}))
        m, pols = make_mechanism(p), make_policies(p)
        train(p, m, pols, rounds=3, per_round=1, seed=1000)
        now = tuple(round(float(s[k]), 12) for s in evaluate(p, m, pols, [0, 1])
                    for k in ["welfare_healthy", "welfare_unhealthy", "discard_risky", "wait_safe"])
        print(f"\n{mech}, {policy}: {now}")
        assert now == expected                      # exactly, not approximately


def test_factors_have_mean_one_the_sd_and_the_correlation_asked():
    rng = np.random.default_rng(0)
    for sd, ar in [(0.1, 0.0), (0.3, 0.0), (0.2, 0.5)]:
        f = yearly_factors(sd, ar, 200000, rng)
        log = np.log(f)
        corr = np.corrcoef(log[:-1], log[1:])[0, 1]
        print(f"\nsd {sd}, ar {ar}: mean {f.mean():.4f} (1), sd of log {log.std():.4f} ({sd}), "
              f"lag-1 correlation {corr:.3f} ({ar})")
        assert abs(f.mean() - 1) < 0.003
        assert abs(log.std() - sd) < 0.003
        assert abs(corr - ar) < 0.01


def test_variability_changes_only_the_kidneys_and_the_same_under_every_mechanism():
    p = load_config("configs/level0.yaml")
    q = load_config("configs/level0.yaml")
    q.kidney_rate_sd = 0.3
    a, b = make_instance(p, 3), make_instance(q, 3)
    for field in ["p_arrival", "p_type", "p_nu", "p_deadline"]:
        assert np.array_equal(getattr(a, field), getattr(b, field))
    assert len(a.k_arrival) != len(b.k_arrival)
    for mech in ["batch", "pi", "oracle"]:          # the world does not depend on the mechanism
        r = load_config("configs/level0.yaml")
        r.kidney_rate_sd, r.mechanism = 0.3, mech
        c = make_instance(r, 3)
        assert np.array_equal(b.k_arrival, c.k_arrival) and np.array_equal(b.factor_risky, c.factor_risky)


def test_yearly_counts_follow_the_factors_in_both_modes():
    for mode in ["independent", "mix"]:
        p = load_config("configs/level0.yaml")
        p.kidney_rate_sd, p.kidney_rate_mode, p.lambda_s, p.lambda_r = 0.3, mode, 2000.0, 2000.0
        inst = make_instance(p, 5)
        year = np.floor(inst.k_arrival).astype(int)
        n = p.horizon
        risky = np.bincount(year[inst.k_risky], minlength=int(n)) / p.lambda_r
        safe = np.bincount(year[~inst.k_risky], minlength=int(n)) / p.lambda_s
        print(f"\n{mode}: corr(risky count, factor) {np.corrcoef(risky, inst.factor_risky)[0, 1]:.3f}, "
              f"corr(safe count, factor) {np.corrcoef(safe, inst.factor_safe)[0, 1]:.3f}, "
              f"corr(safe factor, risky factor) {np.corrcoef(inst.factor_safe, inst.factor_risky)[0, 1]:.3f}")
        assert np.corrcoef(risky, inst.factor_risky)[0, 1] > 0.95
        assert np.corrcoef(safe, inst.factor_safe)[0, 1] > 0.95
        assert np.all(np.abs(risky - inst.factor_risky) < 5 * np.sqrt(inst.factor_risky / p.lambda_r))
        if mode == "mix":           # the total rate is fixed: the factors move in opposite directions
            assert np.allclose(p.lambda_s * inst.factor_safe + p.lambda_r * inst.factor_risky, p.lambda_s + p.lambda_r)
        else:
            assert abs(np.corrcoef(inst.factor_safe, inst.factor_risky)[0, 1]) < 0.5


def test_unknown_mode_is_refused():
    p = load_config("configs/level0.yaml")
    p.kidney_rate_sd, p.kidney_rate_mode = 0.2, "other"
    with pytest.raises(ValueError):
        make_instance(p, 0)


def test_measures_per_year_agree_with_the_run():
    p = small_level1(policy="accept_all", kidney_rate_sd=0.3, kidney_rate_ar=0.5)
    inst = make_instance(p, 2)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(2), record_offers=False)
    tables = make_tables(raw, inst, p)
    years = by_year(tables, p, inst)
    print("\n" + years.head(8).round(3).to_string())
    assert len(years) == 30
    assert years.n_safe.sum() + years.n_risky.sum() == len(inst.k_arrival)
    assert np.allclose(years.factor_risky, inst.factor_risky)
    # risky kidneys discarded after the warm-up: the yearly shares, weighted by the counts, give the run's
    late = years[years.year >= p.warmup]
    whole = summarize(tables, p)["discard_risky"]
    assert np.isclose((late.discard_risky * late.n_risky).sum() / late.n_risky.sum(), whole)
    assert years.welfare_all.iloc[-10:].isna().all() and years.welfare_all.iloc[:20].notna().all()
