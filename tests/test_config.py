import numpy as np
import pytest
import yaml
from kidneysim.config import load_config, rescale


def test_base_loads():
    p = load_config()
    assert p.lambda_p == 500
    assert p.mechanism == "fcfs"


def test_level0_changes_types_and_keeps_defaults():
    p = load_config("configs/level0.yaml")
    assert [t.name for t in p.patient_types] == ["healthy", "unhealthy"]
    assert p.expiry_rounds == 230


# ---------------------------------------------------------------- kidney supply per patient

def test_supply_per_patient_gives_the_old_rates():
    # s = r = 0.4 kidneys per patient at 500 patients/year: 200 safe and 200 risky per year
    p = load_config()
    print(f"\n  s = r = 0.4, 500 patients/year -> lambda_s {p.lambda_s}, lambda_r {p.lambda_r}")
    assert p.lambda_s == 200 and p.lambda_r == 200


def test_supply_per_patient_follows_lambda_p(tmp_path):
    p = load_config(write(tmp_path, "thick.yaml", {"lambda_p": 2000, "risky_per_patient": 0.1}))
    print(f"\n  2000 patients/year, s = 0.4, r = 0.1 -> lambda_s {p.lambda_s}, lambda_r {p.lambda_r}")
    assert p.lambda_s == 800 and p.lambda_r == 200


def test_supply_per_year_still_accepted_and_identical(tmp_path):
    """The old form (lambda_s = lambda_r = 200 per year) gives exactly the default outputs."""
    from kidneysim.mechanisms import make_mechanism
    from kidneysim.policies import make_policies
    from kidneysim.training import train, evaluate
    per_year = write(tmp_path, "per_year.yaml", {"lambda_s": 200, "lambda_r": 200,
                                                 "policy": "wait_table", "patient_types": LEVEL1_TYPES})
    per_patient = write(tmp_path, "per_patient.yaml", {"policy": "wait_table", "patient_types": LEVEL1_TYPES})
    runs = []
    for path in [per_year, per_patient]:
        p = rescale(load_config(path), 200)
        mech, pols = make_mechanism(p), make_policies(p)
        train(p, mech, pols, rounds=3, per_round=1, patience=1, min_rounds=1)
        runs.append(evaluate(p, mech, pols, [0, 1]))
    same = all(a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for a, b in zip(*runs) for k in a)
    print(f"\n  supply per year vs per patient, 200 patients/year: identical outputs {same}")
    assert same


def test_supply_cannot_be_set_both_ways(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, "both.yaml", {"lambda_s": 200, "safe_per_patient": 0.4}))


# ---------------------------------------------------------------- expiry and deterioration in hours


LEVEL1_TYPES = [{"name": "healthy", "share": 0.5, "delta": 0.15, "nu": 0.4},
                {"name": "unhealthy", "share": 0.5, "delta": 0.5, "nu": 0.6}]


def write(tmp_path, name, values):
    """A level file in tmp_path (test scaffolding)."""
    path = tmp_path / name
    path.write_text(yaml.safe_dump(values))
    return str(path)


def test_hours_give_rounds_and_eta(tmp_path):
    # cit_base 10 h, 0.5 h per round: a kidney offered until 125 h has 230 rounds;
    # losing 0.004 per hour means eta = 0.002 per round (level1.yaml at 500 patients/year)
    p = load_config(write(tmp_path, "cit.yaml", {"cit_max": 125, "quality_loss_per_hour": 0.004}))
    print(f"\n  cit_max 125 h, 0.004 per hour, 0.5 h per round -> expiry_rounds {p.expiry_rounds}, eta {p.eta}")
    assert p.expiry_rounds == 230 and p.eta == 0.002


def test_hours_reproduce_level1_exactly(tmp_path):
    """The same model written in hours gives exactly the level-1 outputs (learning included)."""
    from kidneysim.mechanisms import make_mechanism
    from kidneysim.policies import make_policies
    from kidneysim.training import train, evaluate
    hours = write(tmp_path, "level1_hours.yaml", {"cit_max": 125, "quality_loss_per_hour": 0.004,
                                                  "policy": "wait_table", "patient_types": LEVEL1_TYPES})
    runs = []
    for path in ["configs/level1.yaml", hours]:
        p = rescale(load_config(path), 200)
        mech, pols = make_mechanism(p), make_policies(p)
        train(p, mech, pols, rounds=3, per_round=1, patience=1, min_rounds=1)
        runs.append(evaluate(p, mech, pols, [0, 1]))
    same = all(a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for a, b in zip(*runs) for k in a)
    print(f"\n  level1.yaml vs the same model in hours, 200 patients/year: identical outputs {same}")
    assert same


def test_a_file_cannot_set_both_ways(tmp_path):
    for values in [{"cit_max": 125, "expiry_rounds": 230}, {"quality_loss_per_hour": 0.004, "eta": 0.002}]:
        with pytest.raises(ValueError, match="both"):
            load_config(write(tmp_path, "both.yaml", values))


def test_hours_per_round_by_mechanism(tmp_path):
    # rounds of 1 hour for this mechanism: fewer rounds before 125 h, more quality lost per round
    p = load_config(write(tmp_path, "slow.yaml", {"cit_max": 125, "quality_loss_per_hour": 0.004,
                                                  "cit_per_round_by_mechanism": {"fcfs": 1.0}}))
    assert p.cit_per_round == 1.0 and p.expiry_rounds == 115 and p.eta == 0.004
    # written in rounds, only the CIT measure changes
    q = load_config(write(tmp_path, "rounds.yaml", {"cit_per_round_by_mechanism": {"fcfs": 1.0}}))
    assert q.cit_per_round == 1.0 and q.expiry_rounds == 230 and q.eta == 0.0


def test_rescale_keeps_mass_or_hours():
    p = load_config("configs/level1.yaml")                   # 500 patients/year
    ajq, cit = rescale(p, 2000), rescale(p, 2000, scaling="CIT")
    assert (ajq.expiry_rounds, ajq.eta) == (920, 0.0005)     # same epsilon and eta per mass
    assert (cit.expiry_rounds, cit.eta) == (230, 0.002)      # same rounds, same hours
    assert ajq.lambda_s == cit.lambda_s == 800               # s = 0.4 in both
    with pytest.raises(ValueError):
        rescale(p, 2000, scaling="hours")
