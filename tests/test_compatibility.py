"""Blood-group and crossmatch compatibility (compatibility.py)."""
import copy
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.compatibility import (configure, eligible, crossmatch_draw, BLOOD_GROUPS, BIOLOGICAL,
                                     sub_types, typical_cpra)
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.mechanisms.fcfs_then_random import pair_key
from kidneysim.policies import make_policies
from kidneysim.training import train, evaluate
from kidneysim.metrics import aggregate
from kidneysim.theory import level0_fluid_values
from kidneysim.policies.bellman import offer_data
from kidneysim.diagnostics import environment_batch, small_group_deviation
from kidneysim.policies.fixed import accept_all

SETTINGS = {"identical": dict(abo_rule="identical"),
            "identical + crossmatch + permissible": dict(abo_rule="identical", crossmatch=True,
                                                         permissible_for_highly_sensitized=True),
            "compatible": dict(abo_rule="compatible"),
            "compatible + crossmatch": dict(abo_rule="compatible", crossmatch=True),
            "crossmatch only": dict(crossmatch=True)}
# registry name, its parameters (lottery 10 = fcfs_then_random with the first 10 in FCFS order)
MECHANISMS = [("fcfs", {}), ("batch", {"batch_size": 10}), ("oracle", {}), ("predictor", {}), ("pi", {}),
              ("fcfs_then_random", {"fcfs_share": 0.0}), ("fcfs_then_random", {"fcfs_share": 10 / 46})]


def small_level1(**changes):
    """level1.yaml at 100 patients/year over 20 years: a small world, kidneys deteriorate."""
    p = rescale(load_config("configs/level1.yaml"), 100)
    p.horizon, p.warmup = 20.0, 5.0
    for key, value in changes.items():
        setattr(p, key, value)
    return p


def test_off_reproduces_the_outputs_before_compatibility_existed():
    """Numbers recorded with the code before compatibility (commit 9afe23d): level 1, two training
    rounds of the WaitTable learner, then one world, under every mechanism. Exactly equal."""
    recorded = {"fcfs": (964.3599839319336, 22740.016380741574, 395, 19479, 1115),
                "batch": (1181.1476383894683, 21958.734053525317, 26, 35377, 9678),
                "pi": (1187.5381080993202, 21971.73240588809, 27, 2397, 1483),
                "fcfs_then_random": (1159.6326022989244, 22373.139665709376, 43, 6571, 1469),
                "oracle": (1193.2, 21958.734053525317, 26, 1585, 1484),
                "predictor": (964.3599839319336, 22740.016380741574, 395, 19479, 1115)}
    extra = {"batch": {"batch_size": 10}, "fcfs_then_random": {"fcfs_share": 0.0}}
    for mech, expected in recorded.items():
        p = small_level1(mechanism=mech, **extra.get(mech, {}))
        m, pols = make_mechanism(p), make_policies(p)
        train(p, m, pols, rounds=2, per_round=1, seed=50)
        inst = make_instance(p, 3)
        raw = simulate(p, inst, m, pols, np.random.default_rng(3), record_offers=True)
        now = (float(raw["patients"]["utility"].sum()), float(raw["patients"]["end"].sum()),
               int(raw["kidneys"]["outcome"].sum()), int(raw["kidneys"]["n_offers"].sum()),
               int(raw["offers"]["accepted"].sum()))
        print(f"\n{mech}: {now}")
        assert now == expected
        assert set(raw["offers"]) == {"kidney", "patient", "time", "accepted", "patient_type", "nu", "risky",
                                      "d", "wait", "position"} | ({"eligible_risky"} if mech == "pi" else set())


def test_compatibility_on_keeps_the_same_patients_and_kidneys():
    """The sub-types are drawn from new streams: arrivals, health types, nu and deadlines, kidneys,
    and the blood groups and cPRA themselves are those of the world without compatibility."""
    p = load_config("configs/level0.yaml")
    q = configure(p, abo_rule="identical", crossmatch=True)
    a, b = make_instance(p, 4), make_instance(q, 4)
    health = np.array([q.patient_types[j].health == "unhealthy" for j in b.p_type]).astype(int)
    assert np.array_equal(a.p_type, health)
    for field in ["p_arrival", "p_nu", "p_deadline", "k_arrival", "k_risky", "p_blood", "p_cpra", "k_blood"]:
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
    # the sub-type agrees with the patient's own blood group and cPRA bin
    groups = np.array([BLOOD_GROUPS.index(q.patient_types[j].blood_group) for j in b.p_type])
    bins = np.array([q.patient_types[j].cpra_bin for j in b.p_type])
    assert np.array_equal(groups, b.p_blood) and np.array_equal(bins, (b.p_cpra >= 0.8).astype(int))


def test_blood_groups_and_cpra_follow_their_distributions():
    p = rescale(load_config("configs/level0.yaml"), 5000)
    inst = make_instance(p, 0)
    n, m = len(inst.p_blood), len(inst.k_blood)
    for k, g in enumerate(BLOOD_GROUPS):
        patients, kidneys = np.mean(inst.p_blood == k), np.mean(inst.k_blood == k)
        print(f"\n{g}: patients {patients:.4f} (config {p.patient_blood_groups[g]}), kidneys {kidneys:.4f} "
              f"(config {p.kidney_blood_groups[g]})")
        assert abs(patients - p.patient_blood_groups[g]) < 4 * np.sqrt(0.25 / n)
        assert abs(kidneys - p.kidney_blood_groups[g]) < 4 * np.sqrt(0.25 / m)
    c = inst.p_cpra
    for (low, high, prob), share in zip(p.cpra_mixture, [np.mean(c == 0), np.mean((c >= 0.01) & (c < 0.2)),
                                                         np.mean((c >= 0.2) & (c < 0.8)), np.mean((c >= 0.8) & (c < 0.98)),
                                                         np.mean(c >= 0.98)]):
        print(f"cPRA in [{low}, {high}]: {share:.4f} (config {prob})")
        assert abs(share - prob) < 4 * np.sqrt(0.25 / n)
    assert c.max() <= 0.995


def test_sub_types_split_each_health_type():
    p = configure(load_config("configs/level0.yaml"), abo_rule="identical")
    assert len(p.patient_types) == 2 * 4 * 2
    for h, share in [("healthy", 0.5), ("unhealthy", 0.5)]:
        assert np.isclose(sum(t.share for t in p.patient_types if t.health == h), share)
    t = p.patient_types[1]
    assert (t.name, t.blood_group, t.cpra_bin, t.delta, t.nu) == ("healthy_O_sensitized", "O", 1, 0.15, 0.4)
    assert np.isclose(t.share, 0.5 * 0.55 * 0.105)
    print(f"\ntypical cPRA of the bins: {typical_cpra(p, 0):.4f}, {typical_cpra(p, 1):.4f}")
    with pytest.raises(ValueError):
        configure(p, abo_rule="compatible", permissible_for_highly_sensitized=True)
    with pytest.raises(ValueError):
        configure(load_config("configs/level0.yaml"), abo_rule="same")


@pytest.mark.parametrize("setting", list(SETTINGS))
def test_no_incompatible_pair_is_ever_offered(setting):
    """Every rule, every mechanism (the predictor once trained): each offer is an eligible pair,
    and a kidney is offered to the compatible patients in the mechanism's order (rounds counted
    over them only). Transplants respect ABO compatibility (when an ABO rule is on)."""
    for mech, extra in MECHANISMS:
        p = configure(small_level1(mechanism=mech, **extra), **SETTINGS[setting])
        m, pols = make_mechanism(p), make_policies(p)
        train(p, m, pols, rounds=2, per_round=1, seed=60)
        inst = make_instance(p, 5)
        raw = simulate(p, inst, m, pols, np.random.default_rng(5), record_offers=True)
        o = raw["offers"]
        bad = 0
        for kid in np.unique(o["kidney"]):
            rows = o["kidney"] == kid
            bad += (~eligible(kid, o["patient"][rows], inst, p)).sum()
            assert np.array_equal(o["position"][rows], np.arange(rows.sum()))
        k = raw["kidneys"]
        done = k["recipient"] >= 0
        abo = BIOLOGICAL[inst.k_blood[done], inst.p_blood[k["recipient"][done]]].all()
        print(f"\n{setting}, {mech} {extra}: {len(o['kidney'])} offers, {bad} incompatible, "
              f"{done.sum()} transplants, ABO respected {abo}")
        assert bad == 0 and (abo or p.abo_rule == "off")
        assert np.array_equal(o["blood_group"], inst.p_blood[o["patient"]])
        assert np.array_equal(o["cpra"], inst.p_cpra[o["patient"]])


def test_eligibility_rules_by_hand():
    p = load_config("configs/level0.yaml")
    inst = make_instance(p, 0)
    inst.k_blood = np.array([0, 1, 2, 3])                   # kidneys O, A, B, AB
    inst.p_blood = np.array([0, 1, 2, 3, 0, 3])             # patients O, A, B, AB, O, AB
    inst.p_cpra = np.array([0, 0, 0, 0, 0.99, 0.99])
    patients = np.arange(6)
    expect = {"identical": [[1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 1]],
              "permissible": [[1, 0, 0, 0, 1, 1], [0, 1, 0, 0, 0, 1], [0, 0, 1, 0, 0, 1], [0, 0, 0, 1, 0, 1]],
              "compatible": [[1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 0, 1], [0, 0, 0, 1, 0, 1]]}
    for name, table in expect.items():
        q = copy.deepcopy(p)
        q.abo_rule = "compatible" if name == "compatible" else "identical"
        q.permissible_for_highly_sensitized = name == "permissible"
        for kid in range(4):
            assert list(eligible(kid, patients, inst, q).astype(int)) == table[kid], (name, kid)
    q = copy.deepcopy(p)
    q.crossmatch = True                                     # cPRA 0: always; 0.99: only on draws > 0.99
    ok = eligible(0, patients, inst, q)
    draws = crossmatch_draw(0, patients, inst.crossmatch_salt)
    assert list(ok) == list(draws > inst.p_cpra)


def test_crossmatch_draws_are_fixed_per_pair_and_uniform():
    """The same pair gets the same draw whatever the other patients asked, the order, the policy or
    the mechanism (it is a hash, no random stream is used); a new world has new draws; the draws are
    uniform and unrelated to fcfs_then_random's order key."""
    salt = make_instance(load_config("configs/level0.yaml"), 0).crossmatch_salt
    patients = np.arange(100000)
    full = crossmatch_draw(7, patients, salt)
    subset = np.array([5, 99999, 17, 3])
    assert np.array_equal(crossmatch_draw(7, subset, salt), full[subset])
    assert np.array_equal(crossmatch_draw(7, patients, salt), full)
    assert make_instance(load_config("configs/level0.yaml"), 0).crossmatch_salt == salt
    assert make_instance(load_config("configs/level0.yaml"), 1).crossmatch_salt != salt
    order_key = pair_key(7, patients).astype(float)
    corr = np.corrcoef(full, order_key)[0, 1]
    print(f"\nmean {full.mean():.4f}, share > 0.9 {np.mean(full > 0.9):.4f}, correlation with the order key {corr:+.4f}")
    assert abs(full.mean() - 0.5) < 0.005 and abs(np.mean(full > 0.9) - 0.1) < 0.005 and abs(corr) < 0.02
    # in simulations: under two policies and two mechanisms, the crossmatch of every pair offered
    # in both is the same draw (eligibility is the same function of the world)
    p = configure(small_level1(), crossmatch=True)
    inst = make_instance(p, 2)
    offered = []
    for mech, policy in [("fcfs", "wait_table_selective"), ("pi", "safe_only")]:
        q = configure(small_level1(mechanism=mech, policy=policy), crossmatch=True)
        raw = simulate(q, inst, make_mechanism(q), make_policies(q), np.random.default_rng(2))
        offered.append(set(zip(raw["offers"]["kidney"], raw["offers"]["patient"])))
    both = np.array(sorted(offered[0] & offered[1]))
    draws = np.array([crossmatch_draw(k, np.array([pt]), inst.crossmatch_salt)[0] for k, pt in both])
    assert len(both) > 100 and (draws > inst.p_cpra[both[:, 1]]).all()


def test_under_compatible_o_kidneys_go_to_others_never_the_reverse():
    p = configure(rescale(load_config("configs/level0_eq1.yaml"), 500), abo_rule="compatible")
    inst = make_instance(p, 0)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(0), record_offers=False)
    k = raw["kidneys"]
    done = k["recipient"] >= 0
    donor, recipient = inst.k_blood[done], inst.p_blood[k["recipient"][done]]
    o_to_others = np.sum((donor == 0) & (recipient != 0))
    others_to_o = np.sum((donor != 0) & (recipient == 0))
    print(f"\nO kidneys to non-O patients: {o_to_others} of {np.sum(donor == 0)}; non-O kidneys to O patients: {others_to_o}")
    assert o_to_others > 0 and others_to_o == 0


def test_identical_abo_splits_into_four_markets_with_their_own_fluid_values():
    """abo_rule identical, no crossmatch: four independent FCFS lists. With the fixed equilibrium-1
    rules at 2000 patients/year, each blood group matches AJQ's fluid values for its own lambda
    (lambda_p x patient share), s and r (x kidney share / patient share). O and B have a queue;
    A (s = r = 0.53) and AB (s = r = 1) have more kidneys than patients, so no queue in the fluid
    limit (T = 0, everybody transplanted): small waits in the simulation."""
    base = rescale(load_config("configs/level0_eq1.yaml"), 2000)
    p = configure(base, abo_rule="identical")
    o = aggregate(evaluate(p, make_mechanism(p), make_policies(p), [0, 1]))["mean"]
    for g in BLOOD_GROUPS:
        m = copy.deepcopy(base)
        m.lambda_p = base.lambda_p * base.patient_blood_groups[g]
        m.lambda_s = base.lambda_s * base.kidney_blood_groups[g]
        m.lambda_r = base.lambda_r * base.kidney_blood_groups[g]
        f = level0_fluid_values(m)["eq1"]
        sim = {"wait_safe": o[f"wait_blood_{g}_safe"], "wait_risky": o[f"wait_blood_{g}_risky"],
               "share_transplanted_healthy": o[f"share_transplanted_healthy_blood_{g}"],
               "share_transplanted_unhealthy": o[f"share_transplanted_unhealthy_blood_{g}"]}
        print(f"\n{g}: {m.lambda_p:g} patients/year, s = r = {m.lambda_s / m.lambda_p:.3f}   "
              + "   ".join(f"{k} {f[k]:.3f} (sim {v:.3f})" for k, v in sim.items()))
        if f["wait_safe"] > 0:
            assert abs(sim["wait_safe"] - f["wait_safe"]) < 0.07 * f["wait_safe"]
            assert abs(sim["wait_risky"] - f["wait_risky"]) < 0.10 * f["wait_risky"]
            for t in ("healthy", "unhealthy"):
                assert abs(sim[f"share_transplanted_{t}"] - f[f"share_transplanted_{t}"]) < 0.03
        else:
            assert sim["wait_safe"] < 0.1 and sim["wait_risky"] < 0.1
            assert min(sim["share_transplanted_healthy"], sim["share_transplanted_unhealthy"]) > 0.97
    assert o["o_kidneys_to_non_o"] == 0


def test_pooled_bellman_only_pools_the_same_blood_group_and_cpra_bin():
    p = configure(small_level1(), abo_rule="identical", crossmatch=True)
    batch = environment_batch(p, make_mechanism(p), make_policies(p), [0])
    inst, raw = batch[0]
    j = [t.name for t in p.patient_types].index("unhealthy_A")
    same = [i for i, t in enumerate(p.patient_types) if t.blood_group == "A" and t.cpra_bin == 0]
    data = offer_data(batch, j, p, pooled=True)
    mine = np.isin(inst.p_type, same) & (inst.p_arrival > p.warmup)
    expected = np.isin(raw["offers"]["patient"], np.flatnonzero(mine)).sum()
    print(f"\npooled offers of unhealthy_A: {len(data['off_x'])} (sub-types {[p.patient_types[i].name for i in same]})")
    assert sorted(p.patient_types[i].name for i in same) == ["healthy_A", "unhealthy_A"]
    assert len(data["off_x"]) == expected > 0


def test_small_group_copies_the_blood_group_and_cpra_bin():
    """The deviant group of a sub-type has its blood group and cPRA bin (and takes its patients
    only: the other sub-types keep theirs)."""
    p = configure(small_level1(), abo_rule="identical")
    j = [t.name for t in p.patient_types].index("unhealthy_O")
    seen = {}

    def spy(params, mechanism, policies, seeds):
        inst = make_instance(params, seeds[0])
        dev = len(params.patient_types) - 1
        seen["type"] = params.patient_types[dev]
        seen["blood"] = set(inst.p_blood[inst.p_type == dev])
        seen["bins"] = set((inst.p_cpra[inst.p_type == dev] >= 0.8).astype(int))
        base = make_instance(p, seeds[0])
        seen["others"] = all(np.array_equal(inst.p_type == i, base.p_type == i)
                             for i in range(len(p.patient_types)) if i != j)
        return [{"welfare_deviant": 0.0, f"welfare_{p.patient_types[j].name}": 0.0}]

    import kidneysim.diagnostics as diagnostics
    original = diagnostics.evaluate
    diagnostics.evaluate = spy
    try:
        small_group_deviation(p, make_mechanism(p), make_policies(p), j, accept_all(j, p), [0])
    finally:
        diagnostics.evaluate = original
    t = seen["type"]
    print(f"\ndeviant: {t.name}, {t.health}, {t.blood_group}, bin {t.cpra_bin}; patients' groups {seen['blood']}")
    assert (t.health, t.blood_group, t.cpra_bin) == ("unhealthy", "O", 0)
    assert seen["blood"] == {0} and seen["bins"] == {0} and seen["others"]


def test_value_network_sees_blood_group_and_cpra():
    from kidneysim.policies.value_network import ValueNetwork
    p = configure(small_level1(), abo_rule="identical", crossmatch=True)
    net = ValueNetwork(0, p)
    assert net.features == ["wait", "delta", "nu", "blood_O", "blood_A", "blood_B", "blood_AB", "cpra"]
    obs = {"wait": np.array([0.5, 0.5]), "patient_type": np.array([0, 0]), "nu": np.array([0.4, 0.4]),
           "blood_group": np.array([0, 3]), "cpra": np.array([0.0, 0.99])}
    X = net.inputs(obs)
    assert list(X[1]) == [0.5, 0.15, 0.4, 0, 0, 0, 1, 0.99]
    assert ValueNetwork(0, small_level1()).features == ["wait", "delta", "nu"]   # off: unchanged
