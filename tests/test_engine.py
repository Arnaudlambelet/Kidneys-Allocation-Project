import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate, TRANSPLANTED, KIDNEY_TRANSPLANTED, EXPIRED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies


def run(p, seed=0):
    inst = make_instance(p, seed)
    out = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(seed))
    return inst, out


def test_accept_all_uses_every_kidney():
    p = load_config()
    inst, out = run(p)
    late = inst.k_arrival > p.warmup        # by then the list is never empty
    assert (out["kidneys"]["outcome"][late] == KIDNEY_TRANSPLANTED).all()


def test_safe_only_discards_every_risky_kidney():
    p = load_config()
    p.policy = "safe_only"
    inst, out = run(p)
    late_risky = (inst.k_arrival > p.warmup) & inst.k_risky
    assert (out["kidneys"]["outcome"][late_risky] == EXPIRED).all()
    assert (out["kidneys"]["rounds"][late_risky] == p.expiry_rounds).all()


def test_policy_per_type():
    # AJQ equilibrium 1: unhealthy accept risky kidneys, healthy do not
    p = load_config("configs/level0.yaml")
    p.policy = "safe_only"
    p.patient_types[1].policy = "accept_all"
    inst, out = run(p)
    k = out["kidneys"]
    got_risky = k["recipient"][(k["outcome"] == KIDNEY_TRANSPLANTED) & inst.k_risky]
    assert (inst.p_type[got_risky] == 1).all()


def test_each_kidney_goes_to_a_transplanted_patient():
    p = load_config()
    inst, out = run(p)
    k, pat = out["kidneys"], out["patients"]
    used = k["recipient"][k["outcome"] == KIDNEY_TRANSPLANTED]
    assert len(np.unique(used)) == len(used)
    assert (pat["status"][used] == TRANSPLANTED).all()
