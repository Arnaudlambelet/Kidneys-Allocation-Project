import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.output import make_tables, check_invariants


def tables_for(p, seed=0):
    inst = make_instance(p, seed)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(seed))
    return make_tables(raw, inst, p), inst


def test_invariants_hold_for_both_fixed_rules():
    for rule in ["accept_all", "safe_only"]:
        p = load_config("configs/level0.yaml")
        p.policy = rule
        tables, inst = tables_for(p)
        check_invariants(tables, inst, p)


def test_tables_have_one_row_per_patient_and_kidney():
    p = load_config()
    tables, inst = tables_for(p)
    assert len(tables["patients"]) == len(inst.p_arrival)
    assert len(tables["kidneys"]) == len(inst.k_arrival)
    assert set(tables["patients"].outcome) <= {"transplanted", "exited", "censored"}
