"""Q-learning (step 9): hand-made samples, then learning at level 0 checked with step 8's tools.
500 patients/year (Q-learning reads the offers log)."""
from types import SimpleNamespace
import numpy as np
import pytest
from kidneysim.config import load_config, rescale
from kidneysim.engine import WAITING, TRANSPLANTED, EXITED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.qlearning import QLearning
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.policies.bellman import best_response, offer_data
from kidneysim.training import train, evaluate
from kidneysim.metrics import compare
from kidneysim.diagnostics import (environment_batch, deviation_test, model_gain, probe_grid,
                                   path_weights, agreement, compare_values, accept_intervals)

ENV_SEEDS = [2000, 2001, 2002, 2003]
EVAL_SEEDS = [0, 1, 2, 3, 4]
NAMES = ["healthy", "unhealthy"]


def hand_made(p, patients):
    """A fake round. patients: list of (type, arrival, stay, status, offers), offers being
    (wait, risky, accepted). Offers are listed in time order across patients like the engine."""
    arrival = np.array([a for _, a, _, _, _ in patients], float)
    inst = SimpleNamespace(p_type=np.array([t for t, _, _, _, _ in patients]), p_arrival=arrival)
    raw = {"patients": {"end": arrival + np.array([s for _, _, s, _, _ in patients]),
                        "status": np.array([st for _, _, _, st, _ in patients])}}
    rows = [(i, w, r, acc) for i, (_, _, _, _, offs) in enumerate(patients) for w, r, acc in offs]
    rows.sort(key=lambda row: arrival[row[0]] + row[1])          # time order
    nu = np.array([p.patient_types[t].nu for t, _, _, _, _ in patients])
    pid = np.array([r[0] for r in rows])
    raw["offers"] = {"patient": pid, "wait": np.array([r[1] for r in rows]),
                     "risky": np.array([r[2] for r in rows]), "nu": nu[pid],
                     "d": np.zeros(len(rows), int), "accepted": np.array([r[3] for r in rows])}
    return [(inst, raw)]


def test_targets_on_hand_made_round():
    p = load_config("configs/level0.yaml")
    t0 = p.warmup + 1
    pol = QLearning(0, p, start="refuse_all", step=1.0, min_visits=1)   # W = 1: refuse risky
    batch = hand_made(p, [
        # A: declines a risky kidney at 0.12, accepts a safe one at 0.32
        (0, t0, 0.32, TRANSPLANTED, [(0.12, True, False), (0.32, False, True)]),
        # B: declines a risky kidney at 0.12, leaves the list at 0.22
        (0, t0, 0.22, EXITED, [(0.12, True, False)]),
        # ignored: censored after its last offer, arrived in the warm-up, other type
        (0, t0, 20.0, WAITING, [(0.12, True, False)]),
        (0, p.warmup - 1, 0.32, TRANSPLANTED, [(0.32, False, True)]),
        (1, t0, 0.32, EXITED, []),
    ])
    pol.update(batch)
    W = np.round(pol.W, 6)
    print(f"\n  W on bins 0-8: {W[:9]}  (expected 0.5 x5, then 1)")
    # bins 0-4 (start before 0.22): A gets 1 (greedy refuses the risky one, takes the safe
    # one), B gets 0 (left the list) -> 0.5. Bins 5-6: only A -> 1. Beyond: flat -> 1.
    assert np.allclose(pol.W[:5], 0.5)
    assert np.allclose(pol.W[5:], 1.0)


def test_bootstrap_when_patient_accepted_what_greedy_declines():
    p = load_config("configs/level0.yaml")
    t0 = p.warmup + 1
    pol = QLearning(0, p, start="refuse_all", step=1.0, min_visits=1)
    pol.W[:] = 0.5
    pol.W[2] = 0.7       # greedy declines a risky kidney (0.4) everywhere
    # the patient actually accepted a risky kidney at 0.12 (bin 2): the data stops, bootstrap
    pol.update(hand_made(p, [(0, t0, 0.12, TRANSPLANTED, [(0.12, True, True)])]))
    print(f"\n  W on bins 0-3: {np.round(pol.W[:4], 3)}  (expected 0.7: bootstrap on W(bin 2))")
    assert np.allclose(pol.W[:3], 0.7)
    assert np.allclose(pol.W[3:], 0.7)   # beyond the data: flat


def test_best_response_target_on_hand_made_round():
    """Arnaud's Q-learning (qlearning_target = best_response): a declined offer's target is max(next offer,
    Q at the next offer), 0 if the patient then left; censored last offers are dropped. 20 patients
    decline a risky kidney at 0.01 and take a safe one at 0.3, 20 decline and leave: Q = 0.5 at bin 0,
    and every unobserved bin takes the nearest observed value."""
    from kidneysim.policies.qlearning_best_response import QLearning as BestResponseQLearning
    p = load_config("configs/level0.yaml")
    p.policy = "qlearning"
    assert isinstance(make_policies(p)[0], QLearning)              # qlearning_target picks the learner
    p.qlearning_target = "best_response"
    assert isinstance(make_policies(p)[0], BestResponseQLearning)
    t0 = p.warmup + 1
    took_safe = [(0, t0, 0.3, TRANSPLANTED, [(0.01, True, False), (0.3, False, True)])] * 20
    left = [(0, t0, 0.2, EXITED, [(0.01, True, False)])] * 20
    censored = [(0, t0, 20.0, WAITING, [(0.01, True, False)])] * 20
    batch = hand_made(p, took_safe + left + censored)
    inst, raw = batch[0]
    o = raw["offers"]                       # the fields Arnaud's offers reader also needs
    o["kidney"] = np.arange(len(o["patient"]))
    o["position"] = np.zeros(len(o["patient"]), int)
    o["time"] = inst.p_arrival[o["patient"]] + o["wait"]
    o["patient_type"] = inst.p_type[o["patient"]]
    raw["kidneys"] = {"recipient": np.where(o["accepted"], o["patient"], -1)}
    pol = BestResponseQLearning(0, p, step=1.0, min_visits=20)
    t = pol.transitions(batch)
    print(f"\n  transitions: {len(t['bin'])} (expected 40: the censored are dropped)")
    assert len(t["bin"]) == 40
    pol.update(batch)
    print(f"  Q on bins 0-7: {np.round(pol.V[:8], 4)}  (expected 0.5 everywhere)")
    assert np.allclose(pol.V, 0.5)
    assert pol.threshold() == 0.0                 # 0.4 < 0.5 - tie: refuses risky kidneys from wait 0
    with pytest.raises(ValueError):               # it explores by itself
        p.random_declines = 0.1
        make_policies(p)


def test_learned_rule_is_read_through_decide():
    """The logged rule: a threshold learner at level 1 whose V is 0.5 before 1 year and 0.7 after
    accepts risky kidneys (nu = 0.6) while 0.6 * kappa(d) >= 0.5, then refuses even fresh ones."""
    from kidneysim.diagnostics import learned_rule
    from kidneysim.policies.fixed import safe_only
    p = load_config("configs/level1.yaml")
    pol = LearnedThreshold(1, p)
    pol.set_mode("eval")
    pol.V[:] = 0.5
    pol.V[20:] = 0.7                                   # bins from 1.0 year
    rule = learned_rule(pol, p, 1, "unhealthy", [0.0, 0.5, 1.0, 2.0])
    d_star = int(np.floor(np.log(0.6 / 0.5) / p.eta))   # most declines with 0.6 kappa(d) >= 0.5
    d_star = min(d_star, p.expiry_rounds)
    print(f"\n  rule: {rule}\n  expected frontier {d_star} before 1 year, -1 after; refuses from 1.0")
    assert rule["frontier_risky_unhealthy_0"] == rule["frontier_risky_unhealthy_0.5"] == d_star
    assert rule["frontier_risky_unhealthy_1"] == rule["frontier_risky_unhealthy_2"] == -1
    assert rule["refuses_fresh_risky_from_unhealthy"] == 1.0
    assert rule["value_unhealthy_0.5"] == 0.5 and rule["value_unhealthy_2"] == 0.7
    fixed = learned_rule(safe_only(1, p), p, 1, "unhealthy", [0.0])     # no value table: NaN
    assert fixed["frontier_risky_unhealthy_0"] == -1 and np.isnan(fixed["value_unhealthy_0"])
    # the value network has W(obs), a function: read at the same waits, one finite value per wait
    p.policy = "value_network"
    network = make_policies(p)[1]
    network.set_mode("eval")
    rule = learned_rule(network, p, 1, "unhealthy", [0.0, 0.5, 1.0])
    print(f"  value network (untrained): values {[rule[f'value_unhealthy_{w:g}'] for w in (0, 0.5, 1)]}")
    assert all(np.isfinite(rule[f"value_unhealthy_{w:g}"]) for w in (0, 0.5, 1))


def test_explorers_from_arrival():
    """explorers_from = arrival (Arnaud's): explorers decline risky kidneys from wait 0, and stay so
    after a round (explore_from is not moved to the usual acceptance wait)."""
    p = load_config("configs/level0.yaml")
    p.explorers, p.explorers_from, p.explorers_decay = 0.5, "arrival", 1.0
    pol = QLearning(0, p)
    obs = {"risky": np.ones(4000, bool), "nu": np.full(4000, 0.4), "d": np.zeros(4000, int),
           "wait": np.full(4000, 0.01), "patient": np.arange(4000)}
    declined = 1 - pol.decide(obs, np.random.default_rng(0)).mean()
    pol.adapt_explorers(hand_made(p, [(0, p.warmup + 1, 0.3, TRANSPLANTED, [(0.3, False, True)])]))
    print(f"\n  explorers 0.5 from arrival: risky declined at wait 0.01 {declined:.3f}; explore_from "
          f"{pol.explore_from}, share {pol.explorers}")
    assert 0.45 < declined < 0.55 and pol.explore_from == 0.0 and pol.explorers == 0.5


def test_exploration_only_declines():
    p = load_config("configs/level0.yaml")
    rng = np.random.default_rng(0)
    obs = {"risky": np.r_[np.zeros(500, bool), np.ones(500, bool)], "nu": np.full(1000, 0.4),
           "d": np.zeros(1000, int), "wait": np.full(1000, 0.3)}
    pol = QLearning(0, p, start="refuse_all", explore=0.5)
    greedy = obs["nu"] >= 1.0       # nothing yet: refuse risky, accept safe
    greedy = ~obs["risky"] | greedy
    acc = pol.decide(obs, rng)
    print(f"\n  explore 0.5: safe accepted {acc[:500].mean():.2f}, risky accepted {acc[500:].mean():.2f}")
    assert not (acc & ~greedy).any()             # never accepts what greedy refuses
    assert 0.3 < acc[:500].mean() < 0.7           # about half of the safe offers declined
    pol.set_mode("eval")
    assert (pol.decide(obs, rng) == greedy).all()
    assert (QLearning(0, p, start="refuse_all").decide(obs, rng) == greedy).all()   # default 0


def test_random_declines_from_params():
    """Arnaud's exploration: params.random_declines in round 1, x random_declines_decay per round, train
    mode only; off by default (a world with the default params equals one with explore = 0)."""
    p = load_config("configs/level0.yaml")
    assert p.random_declines == 0.0 and p.random_declines_decay == 0.7
    obs = {"risky": np.zeros(20000, bool), "nu": np.full(20000, 0.4), "d": np.zeros(20000, int),
           "wait": np.full(20000, 0.3)}               # safe offers: the rule accepts them all
    p.random_declines = 0.1
    pol = QLearning(0, p)
    declined = [1 - pol.decide(obs, np.random.default_rng(0)).mean()]
    pol.update([])                                   # no data: W unchanged, one more round
    declined.append(1 - pol.decide(obs, np.random.default_rng(1)).mean())
    print(f"\n  random declines: round 1 {declined[0]:.4f} (0.1), round 2 {declined[1]:.4f} (0.07)")
    assert abs(declined[0] - 0.1) < 0.01 and abs(declined[1] - 0.07) < 0.01
    pol.set_mode("eval")
    assert pol.decide(obs, np.random.default_rng(2)).all()

    # off by default: the same world as with explore = 0 given explicitly
    q = rescale(load_config("configs/level0_eq1.yaml"), 200)
    q.horizon, q.warmup = 30, 15
    from kidneysim.setting import make_instance
    from kidneysim.engine import simulate
    runs = []
    for explore in (None, 0.0):
        pols = [QLearning(j, q, explore=explore) for j in range(2)]
        runs.append(simulate(q, make_instance(q, 0), make_mechanism(q), pols, np.random.default_rng(0),
                             record_offers=False))
    assert all(np.array_equal(runs[0]["patients"][k], runs[1]["patients"][k]) for k in ("end", "status"))


def test_train_records_offers_when_a_policy_needs_them():
    p = rescale(load_config("configs/level0.yaml"), 200)
    p.horizon, p.warmup = 30, 15
    p.policy = "qlearning"
    p.patient_types[0].policy = "learned"           # mixed types work too
    pols = make_policies(p)
    assert pols[1].needs_offers and not pols[0].needs_offers
    history = train(p, make_mechanism(p), pols, rounds=2, per_round=1, patience=1, min_rounds=1)
    assert len(history) >= 1 and pols[1].round >= 1   # update() saw the offers log


@pytest.fixture(scope="module")
def trained():
    """Q-learning from both starts, and LearnedThreshold, at level 0, 500 patients/year."""
    out = {}
    for start in ["qlearning", "qlearning_selective", "learned"]:
        p = rescale(load_config("configs/level0.yaml"), 500)
        p.policy = start
        mech, pols = make_mechanism(p), make_policies(p)
        history = train(p, mech, pols, rounds=30, per_round=2)
        out[start] = (p, mech, pols, len(history))
    return out


def test_reaches_equilibrium_1_from_both_starts(trained):
    print()
    for start in ["qlearning", "qlearning_selective"]:
        p, mech, pols, rounds = trained[start]
        h, u = [accept_intervals(pols[j], probe_grid(p, j)) for j in range(2)]
        print(f"  start {start:<20} rounds {rounds:>2}   healthy accept risky: {h:<8}"
              f"unhealthy: {u}   (eq. 1: never / at the waits they reach)")
        assert not pols[0].accepts_risky()[:80].any()     # healthy: never (waits 0-4 years)
        assert pols[1].accepts_risky()[:20].all()         # unhealthy: at least up to 1 year


def test_passes_step_8_checks(trained):
    print()
    for start in ["qlearning", "qlearning_selective"]:
        p, mech, pols, _ = trained[start]
        batch = environment_batch(p, mech, pols, ENV_SEEDS)
        gains = model_gain(p, mech, pols, EVAL_SEEDS)
        for j, name in enumerate(NAMES):
            br = best_response(batch, j, p)
            grid = probe_grid(p, j)
            weights, _ = path_weights(offer_data(batch, j, p), grid)
            agree = agreement(pols[j], br, grid, weights)
            table, gap = compare_values(pols[j].W, br.V)
            one = gains.loc[f"value_{name}"]
            whole = deviation_test(p, mech, pols, j, br, EVAL_SEEDS).loc[f"welfare_{name}"]
            print(f"  {start:<20} {name:<10} on-path agreement {agree['on_path']:.4f}  "
                  f"mean |W - V*| on [0, 2) {gap:.4f}  gain one patient {one['mean']:+.4f} "
                  f"+- {one['ci95']:.4f}  whole type {whole['mean']:+.4f} +- {whole['ci95']:.4f}")
            assert agree["on_path"] >= 0.95
            assert gap < 0.05
            assert abs(one["mean"]) < 0.01
            assert abs(whole["mean"]) <= max(whole["ci95"], 0.005)


def test_same_outcomes_as_learned_threshold(trained):
    _, _, learned, _ = trained["learned"]
    print()
    for start in ["qlearning", "qlearning_selective"]:
        p, mech, pols, _ = trained[start]
        diff = compare(evaluate(p, mech, learned, EVAL_SEEDS), evaluate(p, mech, pols, EVAL_SEEDS))
        for q in ["wait_safe", "wait_risky", "discard_risky", "welfare_healthy", "welfare_unhealthy"]:
            m, ci = diff.loc[q, "mean"], diff.loc[q, "ci95"]
            print(f"  {start:<20} {q:<18} Q-learning - LearnedThreshold = {m:+.4f} +- {ci:.4f}")
            assert abs(m) <= max(ci, 0.005)
