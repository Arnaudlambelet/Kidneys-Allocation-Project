"""metrics.py on small hand-built tables, where every answer is known by hand."""
import dataclasses
import warnings
import numpy as np
import pandas as pd
import pytest
from kidneysim.config import load_config
from kidneysim.metrics import summarize, aggregate, compare, mean_ci


def hand_made():
    """Horizon 20, warm-up 5, settle 10: settled = arrived in (5, 10).

    patient  type       arrival  outcome                 utility
    p0       healthy    2        transplanted (k0) at 6   1      warm-up: not counted as patient
    p1       healthy    6        transplanted (k1) at 8   1      settled
    p2       healthy    7        transplanted (k2) at 10  0.4    settled
    p3       unhealthy  6        transplanted (k3) at 7   0.6    settled
    p4       unhealthy  8        exited at 9              0      settled
    p5       unhealthy  9        censored                 0      settled (still waiting at 20)
    p6       healthy    15       censored                 0      not settled
    p7       healthy    12       exited at 13             0      not settled

    kidney   organ  arrival  outcome       rounds  CIT   recipient
    k0       safe   6        transplanted  0       10    p0  (wait 4)
    k1       safe   8        transplanted  2       11    p1  (wait 2)
    k2       risky  10       transplanted  4       12    p2  (wait 3)
    k3       risky  7        transplanted  1       10.5  p3  (wait 1)
    k4       risky  11       expired       5       12.5
    k5       risky  12       exhausted     1       10.5
    k6       risky  3        expired       5       12.5      warm-up: not counted
    """
    p = load_config("configs/level0.yaml")
    p.horizon, p.warmup = 20, 5
    patients = pd.DataFrame({
        "patient_id": range(8),
        "patient_type": ["healthy", "healthy", "healthy", "unhealthy", "unhealthy", "unhealthy",
                         "healthy", "healthy"],
        "nu": [0.4, 0.4, 0.4, 0.6, 0.6, 0.6, 0.4, 0.4],
        "arrival": [2, 6, 7, 6, 8, 9, 15, 12],
        "end": [6, 8, 10, 7, 9, 20, 20, 13],
        "outcome": ["transplanted"] * 4 + ["exited", "censored", "censored", "exited"],
        "kidney_id": [0, 1, 2, 3, -1, -1, -1, -1],
        "utility": [1, 1, 0.4, 0.6, 0, 0, 0, 0],
    })
    kidneys = pd.DataFrame({
        "kidney_id": range(7),
        "organ_type": ["safe", "safe", "risky", "risky", "risky", "risky", "risky"],
        "arrival": [6, 8, 10, 7, 11, 12, 3],
        "outcome": ["transplanted"] * 4 + ["expired", "exhausted", "expired"],
        "rounds": [0, 2, 4, 1, 5, 1, 5],
        "n_offers": [1, 3, 5, 2, 5, 1, 5],
        "cit_hours": [10, 11, 12, 10.5, 12.5, 10.5, 12.5],
        "kappa": [1.0] * 7,
        "recipient_id": [0, 1, 2, 3, -1, -1, -1],
    })
    return {"patients": patients, "kidneys": kidneys, "offers": pd.DataFrame()}, p


def summary():
    tables, p = hand_made()
    with warnings.catch_warnings():
        warnings.simplefilter("error")     # empty means (unhealthy x safe) must not warn
        return summarize(tables, p)


def test_waits_per_kidney_by_patient_and_kidney_type():
    m = summary()
    assert m["wait_safe"] == pytest.approx(3)          # k0: 4, k1: 2 (p0 arrived in the warm-up, k0 did not)
    assert m["wait_risky"] == pytest.approx(2)         # k2: 3, k3: 1
    assert m["wait_healthy_safe"] == pytest.approx(3)
    assert m["wait_healthy_risky"] == pytest.approx(3)
    assert m["wait_unhealthy_risky"] == pytest.approx(1)
    assert np.isnan(m["wait_unhealthy_safe"])          # no unhealthy patient got a safe kidney


def test_discards():
    m = summary()                                      # k6 arrived in the warm-up: ignored
    assert (m["n_discarded"], m["n_expired"], m["n_exhausted"]) == (2, 1, 1)
    assert m["discard_risky"] == pytest.approx(2 / 4)  # k4, k5 out of k2..k5
    assert m["discard_safe"] == 0
    assert m["discard_all"] == pytest.approx(2 / 6)


def test_rounds_and_cit_over_transplanted_kidneys():
    m = summary()
    assert m["rounds_safe_mean"] == pytest.approx(1)   # 0 and 2
    assert m["rounds_safe_median"] == pytest.approx(1)
    assert m["rounds_safe_q10"] == pytest.approx(0.2)  # linear interpolation between 0 and 2
    assert m["rounds_safe_q90"] == pytest.approx(1.8)
    assert m["rounds_risky_mean"] == pytest.approx(2.5)  # 4 and 1
    assert m["cit_safe_mean"] == pytest.approx(10.5)
    assert m["cit_risky_mean"] == pytest.approx(11.25)


def test_patient_outcomes_after_warmup():
    m = summary()                                      # p0 arrived in the warm-up: ignored
    assert m["n_patients_healthy"] == 4                # p1, p2, p6, p7
    assert (m["n_transplanted_healthy"], m["n_exited_healthy"], m["n_censored_healthy"]) == (2, 1, 1)
    assert m["n_patients_unhealthy"] == 3              # p3, p4, p5
    assert (m["n_transplanted_unhealthy"], m["n_exited_unhealthy"], m["n_censored_unhealthy"]) == (1, 1, 1)


def test_share_transplanted_and_welfare_on_settled_patients():
    m = summary()
    assert m["n_settled_healthy"] == 2                 # p1, p2 (p6, p7 arrived too late)
    assert m["share_transplanted_healthy"] == pytest.approx(1.0)
    assert m["welfare_healthy"] == pytest.approx((1 + 0.4) / 2)
    assert m["n_settled_unhealthy"] == 3               # p3, p4, p5: the censored p5 counts as 0
    assert m["n_censored_settled_unhealthy"] == 1
    assert m["share_transplanted_unhealthy"] == pytest.approx(1 / 3)
    assert m["welfare_unhealthy"] == pytest.approx(0.6 / 3)


def test_settle_is_a_parameter():
    tables, p = hand_made()
    assert p.settle == 10                              # from base.yaml
    m = summarize(tables, p, settle=12)                # settled = arrived in (5, 8): p1, p2, p3
    assert m["n_settled_unhealthy"] == 1
    assert m["share_transplanted_unhealthy"] == pytest.approx(1.0)
    # the same through the config, as a level file or an experiment would set it
    pd.testing.assert_series_equal(pd.Series(summarize(tables, dataclasses.replace(p, settle=12))), pd.Series(m))


def test_mean_ci_uses_student_t_and_skips_nan():
    mean, half, n = mean_ci([1, 3, 5, np.nan])
    assert (mean, n) == (3, 3)
    assert half == pytest.approx(4.303 * 2 / np.sqrt(3), rel=1e-3)   # t(0.975, 2) = 4.303, sd = 2
    assert np.isnan(mean_ci([7])[1])                                  # one value: CI is NaN
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(mean_ci([np.nan, np.nan])[0])                 # nothing: NaN, no warning


def test_aggregate_over_seeds():
    agg = aggregate([{"x": 1, "y": np.nan}, {"x": 3, "y": np.nan}, {"x": 5, "y": 2}])
    assert agg.loc["x", "mean"] == 3 and agg.loc["x", "n"] == 3
    assert agg.loc["y", "mean"] == 2 and agg.loc["y", "n"] == 1


def test_compare_is_paired():
    # B - A is 1, 2, 3 on the three seeds: the seed-to-seed noise (10, 20, 30) cancels
    a = [{"x": 10}, {"x": 20}, {"x": 30}]
    b = [{"x": 11}, {"x": 22}, {"x": 33}]
    diff = compare(a, b)
    assert diff.loc["x", "mean"] == pytest.approx(2)
    assert diff.loc["x", "ci95"] == pytest.approx(4.303 * 1 / np.sqrt(3), rel=1e-3)
    with pytest.raises(AssertionError):
        compare(a, b[:2])


def test_recipient_rank_and_share_lottery():
    """Hand-made tables, changed so that k2 (arrives at 10) goes to p5 (arrived at 9) while p2 (arrived
    at 7) is still waiting: k2's recipient has 1 earlier patient waiting, the others 0 (p0 left at 6,
    p1 at 8, p3 at 7, p4 at 9)."""
    tables, p = hand_made()
    pat, kid = tables["patients"], tables["kidneys"]
    pat.loc[2, ["end", "outcome", "kidney_id", "utility"]] = [20, "censored", -1, 0]
    pat.loc[5, ["end", "outcome", "kidney_id", "utility"]] = [10, "transplanted", 2, 0.6]
    kid.loc[2, "recipient_id"] = 5
    m = summarize(tables, p)
    assert m["recipient_rank_mean"] == pytest.approx(0.25)     # k0, k1, k2, k3: 0, 0, 1, 0
    assert m["recipient_rank_median"] == pytest.approx(0)
    assert np.isnan(m["share_lottery"])                       # FCFS: no random part
    p.mechanism, p.fcfs_share, p.expiry_rounds = "fcfs_then_random", 0.4, 5   # q = 2
    assert summarize(tables, p)["share_lottery"] == pytest.approx(2 / 4)       # rounds 2 and 4 of 0, 2, 4, 1


def test_measures_used_by_the_sweep():
    """welfare_all, rounds per patient type, kappa, cit_all, risky_to_<type> (added for the sweep)."""
    tables, p = hand_made()
    tables["kidneys"]["kappa"] = [1.0, 0.9, 0.8, 0.7, 1.0, 1.0, 1.0]
    m = summarize(tables, p)
    assert m["welfare_all"] == pytest.approx((1 + 0.4 + 0.6 + 0 + 0) / 5)   # settled p1..p5
    assert m["rounds_healthy_safe"] == pytest.approx(1)     # k0 (0) and k1 (2)
    assert m["rounds_healthy_risky"] == pytest.approx(4)    # k2
    assert m["rounds_unhealthy_risky"] == pytest.approx(1)  # k3
    assert np.isnan(m["rounds_unhealthy_safe"])
    assert m["kappa_safe"] == pytest.approx(0.95)           # k0, k1
    assert m["kappa_risky"] == pytest.approx(0.75)          # k2, k3 (k4, k5 not transplanted)
    assert m["cit_all"] == pytest.approx((10 + 11 + 12 + 10.5) / 4)
    assert m["cit_transplanted_mean"] == pytest.approx(m["cit_all"])
    assert m["cit_transplanted_median"] == pytest.approx(10.75)   # 10, 10.5, 11, 12
    assert m["cit_transplanted_q90"] == pytest.approx(11.7)
    assert m["risky_to_healthy"] == pytest.approx(1 / 4)    # k2 out of k2..k5
    assert m["risky_to_unhealthy"] == pytest.approx(1 / 4)  # k3


def test_welfare_by_nu_third_when_nu_is_drawn_per_patient():
    tables, p = hand_made()
    assert not any("_nu_" in k for k in summarize(tables, p))   # point mass: no new measures
    p.patient_types[1].nu_spread = 0.3          # unhealthy nu in [0.3, 0.9]: thirds cut at 0.5 and 0.7
    tables["patients"].loc[[3, 4, 5], "nu"] = [0.35, 0.7, 0.85]   # p3 low, p4 mid -> high (edge), p5 high
    m = summarize(tables, p)
    print(f"\nunhealthy welfare by nu third: {[m[f'welfare_unhealthy_nu_{k}'] for k in ['low', 'mid', 'high']]}")
    assert m["welfare_unhealthy_nu_low"] == pytest.approx(0.6)     # p3, transplanted risky
    assert np.isnan(m["welfare_unhealthy_nu_mid"])                  # nobody: 0.7 is the upper third
    assert m["welfare_unhealthy_nu_high"] == pytest.approx(0.0)    # p4 exited, p5 censored
    assert not any(k.startswith("welfare_healthy_nu") for k in m)  # healthy keep a point mass
