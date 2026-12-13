"""Mechanisms (preliminary): batch and screening reduce to FCFS in the cases where they must."""
import numpy as np
from kidneysim.config import load_config, rescale
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.offers import available_offers


def run(p, mechanism_name, seed=0):
    """One level-1 world (200 patients/year) under a mechanism, fixed equilibrium-1 style rules."""
    p.mechanism = mechanism_name
    inst = make_instance(p, seed)
    return simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(seed))


def same(a, b):
    return all(np.array_equal(a[part][k], b[part][k]) for part in ("patients", "kidneys", "offers")
               for k in a[part])


def level1(policy="safe_only", unhealthy="accept_all"):
    p = rescale(load_config("configs/level1.yaml"), 200)
    p.policy, p.patient_types[1].policy = policy, unhealthy
    return p


def test_batch_of_one_is_fcfs():
    p = level1()
    p.batch_size = 1
    assert same(run(p, "fcfs"), run(p, "batch"))
    p.batch_size = 5
    assert not same(run(p, "fcfs"), run(p, "batch"))          # and k = 5 does change something


def test_screening_that_predicts_everyone_accepts_is_fcfs():
    # predictor before any training: no model, everybody predicted to accept -> FCFS order
    p = level1()
    assert same(run(p, "fcfs"), run(p, "predictor"))
    # oracle with patients who accept everything: everybody predicted to accept -> FCFS order
    p = level1("accept_all", None)
    assert same(run(p, "fcfs"), run(p, "oracle"))
    # with selective patients the oracle does reorder
    assert not same(run(level1(), "fcfs"), run(level1(), "oracle"))


def test_available_offers_in_a_batch():
    # one kidney, rounds of 3: positions 0-2 decline (round 0), position 4 wins in round 1;
    # position 5, asked in the same round but after the winner, could not have got it
    raw = {"offers": {"kidney": np.zeros(6, int), "patient": np.arange(6), "d": np.array([0, 0, 0, 1, 1, 1]),
                      "position": np.arange(6)},
           "kidneys": {"recipient": np.array([4])}}
    assert list(available_offers(raw)) == [True, True, True, True, True, False]


def test_fcfs_then_random_with_the_whole_budget_is_fcfs():
    p = level1()
    p.fcfs_share = 1.0                     # q = expiry_rounds: the random part is never reached
    assert same(run(p, "fcfs"), run(p, "fcfs_then_random"))
    p.fcfs_share = 0.0
    assert not same(run(p, "fcfs"), run(p, "fcfs_then_random"))


def test_fcfs_then_random_order():
    from kidneysim.mechanisms.fcfs_then_random import FCFSThenRandom
    p = level1()
    p.fcfs_share = 0.1                     # q = 0.1 * 92 rounds = 9 patients at 200/year
    mech = FCFSThenRandom(p)
    waiting = np.arange(1000, 1400)
    order = mech.order(7, waiting, None, 0.0)
    assert mech.q == 9 and list(order[:9]) == list(waiting[:9])          # the head in FCFS order
    assert sorted(order) == list(waiting)                                # a permutation
    assert (mech.order(7, waiting, None, 0.0) == order).all()            # fixed for this kidney
    # the same patients keep their relative order when others leave the list (common random numbers)
    some = waiting[9:][::3]
    keep = np.isin(order[9:], some)
    sub = FCFSThenRandom(p)
    sub.q = 0
    assert (sub.order(7, some, None, 0.0) == order[9:][keep]).all()
    # the random part is unrelated to the wait, and differs from one kidney to the next
    rest = order[9:]
    print(f"\n  rank correlation of the random part with the arrival order: "
          f"{np.corrcoef(np.argsort(np.argsort(rest)), np.arange(len(rest)))[0, 1]:+.3f}")
    assert abs(np.corrcoef(rest, np.arange(len(rest)))[0, 1]) < 0.15
    assert not (mech.order(8, waiting, None, 0.0)[9:] == rest).all()


def test_start_world_gives_a_test_group_its_medical_type_and_its_rule():
    from types import SimpleNamespace
    from kidneysim.config import PatientType
    from kidneysim.surrogate import Constant
    from kidneysim.policies.fixed import accept_all, safe_only
    p = level1()
    p.mechanism = "predictor"
    predictor = make_mechanism(p)
    # a model for the unhealthy (delta 0.5) and risky kidneys that predicts "decline"
    predictor.models[(0.5, True)] = Constant(classify=True).fit(np.zeros((2, 2)), np.zeros(2))
    group = list(p.patient_types) + [PatientType("deviant", 0.03, 0.5, 0.6)]   # same delta as type 1
    world = SimpleNamespace(**{**vars(p), "patient_types": group})
    predictor.start_world(world, None)
    inst = SimpleNamespace(k_risky=np.array([True]), p_type=np.array([0, 1, 2]), p_arrival=np.zeros(3))
    yes = predictor.predict(0, np.arange(3), inst, 1.0)
    assert list(yes) == [True, False, False]       # type 0 has no model; the group uses type 1's
    # the oracle asks the rules of the simulation it is in, the group's included
    p.mechanism = "oracle"
    oracle = make_mechanism(p)
    oracle.start_world(world, [accept_all(0, p), accept_all(1, p), safe_only(2, p)])
    inst.p_nu = np.full(3, 0.6)
    assert list(oracle.predict(0, np.arange(3), inst, 1.0)) == [True, True, False]


def test_pi_skips_patients_who_declined_a_risky_kidney():
    from types import SimpleNamespace
    p = level1()
    p.mechanism = "pi"
    pi = make_mechanism(p)
    pi.start_world(p, None)
    inst = SimpleNamespace(p_arrival=np.zeros(5), k_risky=np.array([True, False, True]))
    waiting = np.arange(5)
    assert list(pi.order(0, waiting, inst, 0.0)) == [0, 1, 2, 3, 4]
    pi.on_decline(np.array([0, 1]), 0, 0.0)                 # 0 and 1 decline a risky kidney
    assert list(pi.order(1, waiting, inst, 0.0)) == [0, 1, 2, 3, 4]      # safe: everybody
    pi.on_decline(np.array([2]), 1, 0.0)                    # declining a safe one changes nothing
    assert list(pi.order(2, waiting, inst, 0.0)) == [2, 3, 4]            # risky: not 0 and 1
    assert list(pi.view(np.arange(5))["eligible_risky"]) == [False, False, True, True, True]
    pi.start_world(p, None)                                 # a new world: everybody eligible again
    assert list(pi.order(2, waiting, inst, 0.0)) == [0, 1, 2, 3, 4]


def test_pi_has_the_welfare_of_fcfs_without_expiry():
    """AJQ Prop. 11 at level 0 (equilibrium-1 rules): Pi = FCFS with epsilon = infinity."""
    from kidneysim.training import evaluate
    from kidneysim.metrics import aggregate
    p = rescale(load_config("configs/level0_eq1.yaml"), 500)
    runs = {}
    for name, mechanism, expiry in [("FCFS", "fcfs", p.expiry_rounds), ("FCFS, eps = inf", "fcfs", 10 ** 9),
                                    ("Pi", "pi", p.expiry_rounds)]:
        q = rescale(load_config("configs/level0_eq1.yaml"), 500)
        q.mechanism, q.expiry_rounds = mechanism, expiry
        runs[name] = aggregate(evaluate(q, make_mechanism(q), make_policies(q), [0, 1, 2]))["mean"]
    print()
    for name, m in runs.items():
        print(f"  {name:<16} welfare {m['welfare_healthy']:.4f} / {m['welfare_unhealthy']:.4f}, "
              f"T_risky {m['wait_risky']:.3f}, risky discarded {100 * m['discard_risky']:.1f}%")
    for q in ["welfare_healthy", "welfare_unhealthy", "wait_safe", "wait_risky", "discard_risky"]:
        assert abs(runs["Pi"][q] - runs["FCFS, eps = inf"][q]) < 1e-12
    assert runs["FCFS"]["discard_risky"] > 0.01               # at 500/year FCFS loses some (knife-edge)


def test_two_state_bellman_is_bellman_when_nobody_becomes_ineligible():
    from kidneysim.policies.bellman import backward, backward_two_states
    w, n, per_bin = 0.05, 200, 1000
    bins = np.arange(n) * w
    def data(x, risky, accepted):
        return {"bins": bins, "bin_width": w, "exposure": np.full(n, per_bin * w),
                "exposure_eligible": np.full(n, per_bin * w),
                "off_bin": np.repeat(np.arange(n), len(x)), "off_x": np.tile(x, n),
                "off_risky": np.tile(risky, n), "off_accepted": np.tile(accepted, n)}
    # no risky offer at all: no decision can make a patient ineligible
    safe = data(np.ones(100), np.zeros(100, bool), np.ones(100, bool))
    V, V_ineligible = backward_two_states(safe, 0.5)
    assert np.array_equal(V, backward(safe, 0.5)) and np.array_equal(V_ineligible, V)
    # policy values when every risky offer is accepted: nobody declines one
    x = np.r_[np.ones(100), np.full(150, 0.6)]
    every = data(x, x < 1, np.ones(250, bool))
    assert np.allclose(backward_two_states(every, 0.5, "policy")[0], backward(every, 0.5, "policy"), atol=1e-12)


def test_learners_ignore_offers_taken_earlier_in_the_same_round():
    """Batch round of 2 for a risky kidney: patient 0 accepts it; patient 1, asked in the same round
    after her, could not have got it. Patient 1 later accepts a safe kidney. Neither the bandit's
    replay nor qlearning's (or the value network's) targets may count that risky offer for patient 1."""
    from types import SimpleNamespace
    from kidneysim.engine import TRANSPLANTED
    from kidneysim.policies.bandit import ThresholdBandit
    from kidneysim.policies.qlearning import QLearning
    p = load_config("configs/level0.yaml")                  # warm-up 25, horizon 50; healthy nu = 0.4
    t0 = 26.0
    inst = SimpleNamespace(p_type=np.array([0, 0]), p_arrival=np.array([t0, t0]), p_nu=np.full(2, 0.4))
    raw = {"patients": {"end": t0 + np.array([0.1, 1.0]), "status": np.array([TRANSPLANTED, TRANSPLANTED]),
                        "utility": np.array([0.4, 1.0])},
           "kidneys": {"recipient": np.array([0, 1])},
           "offers": {"kidney": np.array([0, 0, 1]), "patient": np.array([0, 1, 1]),
                      "wait": np.array([0.1, 0.1, 1.0]), "risky": np.array([True, True, False]),
                      "nu": np.full(3, 0.4), "d": np.zeros(3, int), "position": np.array([0, 1, 0]),
                      "patient_type": np.zeros(3, int),
                      "accepted": np.array([True, False, True])}}
    bandit = ThresholdBandit(0, p)
    bandit.arm_of = lambda patients: np.array([8 if i == 0 else 0 for i in patients])   # always / never
    utility = bandit.replay([(inst, raw)])[0]
    assert np.allclose(utility[1], 1.0)          # every arm of patient 1 ends with the safe kidney
    qlearning = QLearning(0, p, start="accept_all")          # greedy accepts everything
    bins, targets = qlearning.samples([(inst, raw)])
    assert sorted(targets[bins == 0]) == [0.4, 1.0]          # patient 1's first available offer is safe
    from kidneysim.policies.value_network import ValueNetwork
    network = ValueNetwork(0, p, start="accept_all")         # same targets as qlearning
    bins, _, targets = network.samples([(inst, raw)])
    assert sorted(targets[bins == 0]) == [0.4, 1.0]


def test_random_part_in_rounds_of_L():
    """fcfs_then_random with random_batch_size L: one patient per round in the FCFS part, then L per
    round; the kidney still expires after expiry_rounds rounds, so up to q + L * (expiry - q) patients."""
    p = load_config("configs/level0.yaml")
    p.mechanism, p.expiry_rounds, p.fcfs_share, p.random_batch_size = "fcfs_then_random", 20, 0.25, 4  # q = 5
    mech = make_mechanism(p)
    assert mech.rounds(12).tolist() == [0, 1, 2, 3, 4, 5, 5, 5, 5, 6, 6, 6]
    p.horizon, p.warmup = 10.0, 2.0
    inst = make_instance(p, 0)
    raw = simulate(p, inst, mech, make_policies(p), np.random.default_rng(0))
    k = raw["kidneys"]
    assert k["rounds"].max() <= p.expiry_rounds
    assert k["n_offers"].max() <= 5 + 4 * 15
    assert (k["n_offers"][k["outcome"] == 1] == 5 + 4 * 15).all()        # expired: the whole budget asked


def test_pi_literal_skips_patients_who_declined_a_safe_kidney():
    """The paper's wording: risky kidneys only to patients who never declined a SAFE kidney."""
    from types import SimpleNamespace
    p = level1()
    p.mechanism = "pi_literal"
    pi = make_mechanism(p)
    pi.start_world(p, None)
    inst = SimpleNamespace(p_arrival=np.zeros(5), k_risky=np.array([True, False, True]))
    waiting = np.arange(5)
    pi.order(0, waiting, inst, 0.0)
    pi.on_decline(np.array([0, 1]), 0, 0.0)                 # declining a risky kidney changes nothing
    assert list(pi.order(1, waiting, inst, 0.0)) == [0, 1, 2, 3, 4]      # safe: everybody
    pi.on_decline(np.array([2]), 1, 0.0)                    # 2 declines a safe kidney
    assert list(pi.order(2, waiting, inst, 0.0)) == [0, 1, 3, 4]         # risky: not 2
    assert pi.offers_depend_on_decisions and not pi.excludes_risky_decliners


def test_pooled_agreement_is_one_for_the_pooled_best_response():
    """decision_agreement of the pooled best response with itself, on the type's own path, is 1. Level 0,
    AJQ's equilibrium-1 rules: the unhealthy's pooled best response takes risky kidneys up to ~0.55 years,
    where the unhealthy meet them, so 'never accept a risky kidney' disagrees there."""
    from kidneysim.diagnostics import environment_batch, probe_grid, path_weights, decision_agreement
    from kidneysim.policies.bellman import best_response, offer_data
    p = rescale(load_config("configs/level0_eq1.yaml"), 500)
    p.horizon, p.warmup = 40.0, 20.0
    mech, pols = make_mechanism(p), make_policies(p)
    batch = environment_batch(p, mech, pols, [0])
    for j in range(2):
        pooled = best_response(batch, j, p, pooled=True)
        grid = probe_grid(p, j, d=np.arange(0, p.expiry_rounds + 1, 2))
        weights = path_weights(offer_data(batch, j, p), grid)[0]
        assert decision_agreement(pooled, pooled, grid, weights) == 1.0
        refuse_risky = decision_agreement(make_policies(p)[0], pooled, grid, weights)    # healthy: safe_only
        print(f"  type {j}: agreement of 'never accept a risky kidney' with the pooled best response {refuse_risky:.3f}")
        if j == 1:        # the unhealthy's best response takes risky kidneys at short waits
            assert refuse_risky < 1.0


def test_predictor_scores_each_round_on_the_next_rounds_offers():
    from kidneysim.surrogate import Constant
    p = level1()
    p.mechanism = "predictor"
    predictor = make_mechanism(p)
    # by hand: a model that always says "decline", on 1 acceptor and 3 decliners
    predictor.models[(0.5, True)] = Constant(classify=True).fit(np.zeros((2, 2)), np.zeros(2))
    o = {"patient_type": np.array([1, 1, 1, 1]), "risky": np.array([True] * 4),
         "wait": np.array([0.1, 0.5, 1.0, 2.0]), "d": np.zeros(4, int), "accepted": np.array([1, 0, 0, 0])}
    predictor.score_next_round(o)
    row = predictor.next_round_scores[-1]
    print(f"\nhand-made: accuracy {row['accuracy']} (0.75), Brier {row['brier']} (0.25), AUC {row['auc']} (0.5)")
    assert (row["round"], row["n"], row["accuracy"], row["brier"], row["auc"]) == (1, 4, 0.75, 0.25, 0.5)

    # in worlds: round 1 has no model yet (nothing scored), round 2 is scored by round 1's models
    predictor = make_mechanism(p)
    worlds = [(make_instance(p, s), run(p, "predictor", seed=s)) for s in (0, 1)]
    predictor.update(worlds[:1])
    assert predictor.next_round_scores == []
    predictor.update(worlds[1:])
    rows = predictor.next_round_scores
    for r in rows:
        print(f"round {r['round']} type {r['patient_type']} risky {r['risky']}: n {r['n']}, AUC {r['auc']:.3f}, "
              f"accuracy {r['accuracy']:.3f}, Brier {r['brier']:.3f}")
    # fixed rules: every pair with a model is scored (a pair with too few offers has none); the
    # decisions are deterministic, so the models are perfect (AUC undefined: one class)
    assert len(rows) >= 2 and {r["round"] for r in rows} == {2}
    assert all(0 <= r["brier"] <= 1 and 0 <= r["accuracy"] <= 1 for r in rows)
