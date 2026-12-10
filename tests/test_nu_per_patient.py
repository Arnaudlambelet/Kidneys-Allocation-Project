"""nu drawn per patient: the shared value network learns a value of waiting that depends on nu."""
import numpy as np
import pytest
from kidneysim.config import load_config
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train


@pytest.mark.slow
def test_shared_network_value_of_waiting_rises_with_nu():
    """Level 0, unhealthy nu in [0.2, 1.0]: a patient who values risky kidneys more expects more
    from waiting (they will take one), so W(wait, delta, nu) must increase with nu. The tabular
    learners keep one V(wait) per type, whatever the patient's nu."""
    p = load_config("configs/level0_nu_spread.yaml")
    p.patient_types[0].nu_spread, p.patient_types[1].nu_spread = 0.3, 0.4
    p.policy = "value_network_shared"
    mech, pols = make_mechanism(p), make_policies(p)
    rounds = len(train(p, mech, pols, rounds=30, per_round=2))
    unhealthy = pols[1]
    waits = np.array([0.1, 0.3, 0.5])
    W = {nu: unhealthy.W({"wait": waits, "nu": np.full(3, nu), "patient_type": np.full(3, 1)})
         for nu in [0.3, 0.6, 0.9]}
    print(f"\n{rounds} rounds; unhealthy W at waits {waits.tolist()}: "
          + "; ".join(f"nu {nu}: {np.round(w, 3).tolist()}" for nu, w in W.items()))
    assert (W[0.9] - W[0.3] > 0.05).all()
    assert (W[0.9] > W[0.6] + 0.05).all()
    # between nu 0.3 and 0.6 W is nearly flat (0.315 vs 0.317 at wait 0.1 in the recorded run):
    # both mostly wait for a safe kidney; only high-nu patients count on risky ones


def test_small_group_is_drawn_like_its_type(monkeypatch):
    """diagnostics.small_group_deviation: the test group keeps the type's nu spread (and delta, nu)."""
    from kidneysim import diagnostics
    seen = {}

    def fake_evaluate(q, mechanism, policies, seeds):
        seen["types"] = q.patient_types
        return [{"welfare_deviant": 0.5, "welfare_unhealthy": 0.4}] * len(seeds)

    monkeypatch.setattr(diagnostics, "evaluate", fake_evaluate)
    p = load_config("configs/level0_nu_spread.yaml")
    p.patient_types[1].policy = "accept_all"
    g = diagnostics.small_group_deviation(p, None, [None, None], 1, None, [0, 1], share=0.03)
    deviant = seen["types"][-1]
    assert (deviant.name, deviant.share, deviant.delta, deviant.nu, deviant.nu_spread, deviant.policy) == \
           ("deviant", 0.03, 0.5, 0.6, 0.2, None)
    assert abs(seen["types"][1].share - 0.47) < 1e-12 and p.patient_types[1].share == 0.5   # params untouched
    assert abs(g["mean"] - 0.1) < 1e-12
