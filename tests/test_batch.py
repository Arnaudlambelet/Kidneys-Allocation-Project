"""Swiss batch mechanism (step 11): k patients are offered each kidney at once."""
import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate, KIDNEY_TRANSPLANTED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies


def run(params, seed=0):
    inst = make_instance(params, seed)
    raw = simulate(params, inst, make_mechanism(params), make_policies(params),
                   np.random.default_rng(seed), record_offers=False)
    return inst, raw


def small(path, **changes):
    p = load_config(path)
    p.lambda_p, p.lambda_s, p.lambda_r, p.expiry_rounds = 200, 80, 80, 92
    p.horizon, p.warmup = 20.0, 5.0
    for k, v in changes.items():
        setattr(p, k, v)
    return p


def test_batch_of_one_is_fcfs():
    """With k = 1 every kidney goes to the same patient as under FCFS."""
    _, a = run(small("configs/level0_eq1.yaml"))
    _, b = run(small("configs/level0_eq1.yaml", mechanism="batch", batch_size=1))
    for f in ("outcome", "recipient", "rounds", "n_offers"):
        assert np.array_equal(a["kidneys"][f], b["kidneys"][f])
    assert np.array_equal(a["patients"]["utility"], b["patients"]["utility"])


def test_rounds_count_groups_of_k():
    """A kidney accepted in round d was shown to the whole groups 0..d: n_offers in (d k, (d+1) k]."""
    k = 5
    _, raw = run(small("configs/level0_eq1.yaml", mechanism="batch", batch_size=k))
    kid = raw["kidneys"]
    used = kid["outcome"] == KIDNEY_TRANSPLANTED
    d, n = kid["rounds"][used], kid["n_offers"][used]
    print(f"\n    k = 5: {used.sum()} transplants, mean round {d.mean():.2f}, mean patients shown {n.mean():.1f}")
    assert np.all(n > d * k) and np.all(n <= (d + 1) * k)


def test_batch_places_risky_kidneys_in_fewer_rounds():
    """Same patients' rules (equilibrium 1): offering to 10 at once cuts the rounds before a
    risky kidney is accepted, so with deterioration it arrives fresher."""
    def rounds(k):
        p = small("configs/level0_eq1.yaml", mechanism="batch", batch_size=k)
        inst, raw = run(p)
        used = (raw["kidneys"]["outcome"] == KIDNEY_TRANSPLANTED) & inst.k_risky
        return raw["kidneys"]["rounds"][used].mean()
    r1, r10 = rounds(1), rounds(10)
    print(f"\n    rounds before a risky kidney is accepted: k = 1 -> {r1:.1f}, k = 10 -> {r10:.1f}")
    assert r10 < r1 / 3
