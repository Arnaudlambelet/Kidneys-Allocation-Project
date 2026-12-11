"""Smoke test of every component: one quick run each, at a small scale, PASS / FAIL / SKIP with key numbers.

    python experiments/smoke_all.py               # everything (~10-15 min)
    python experiments/smoke_all.py --only agents lottery

Not a validation (the tests and the experiments do that): it checks that each part runs end to end
on the current code and gives sane numbers. Scale 200 patients/year (AJQ scaling: eps and eta per
mass kept), horizon 35 years with a 20-year warm-up, short training (at most 8 rounds, 1 world per
round), 2 evaluation worlds. Level 1 parameters unless stated. Components:
  mechanisms   every mechanism with the threshold learner (invariants of the output tables, welfare)
  agents       threshold, qlearning, bandit, value_network (and threshold with 5% explorers) under
               FCFS, with diagnostics.certify (Bellman gains, small groups)
  bellman      level 0, AJQ's equilibrium-1 rules, 500 patients/year, 5 worlds: one-patient Bellman gain ~ 0,
               small group ~ 0
  predictor    P(accept | delta, nu, wait, d, risky) on logged offers: a logistic model, AUC on a
               held-out world; and the predictor screening mechanism (in "mechanisms")
  surrogate    a small sweep (8 settings of eps, s, r at level 0), ridge fitted, cross-validated
  nu_spread    nu drawn per patient: welfare by third of the nu range
  lottery      FCFS for 10 patients then random order, 5 per round; share_lottery, recipient rank
  compatibility  skipped while the branch is not merged
Saved in results/smoke_all/smoke_all.txt.
"""
import argparse
import importlib.util
import sys
import time
import traceback
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train, evaluate
from kidneysim.output import make_tables, check_invariants, recorded_output, save_result
from kidneysim.metrics import aggregate
from kidneysim.diagnostics import certify, environment_batch, initial_values, small_group_deviation
from kidneysim.policies.bellman import best_response

SCALE, HORIZON, WARMUP, ROUNDS = 200, 35.0, 20.0, 8
EVAL = [0, 1]
# name -> (registry name, parameters)
MECHANISMS = {"fcfs": ("fcfs", {}), "batch10": ("batch", {"batch_size": 10}), "oracle": ("oracle", {}),
              "predictor": ("predictor", {}), "pi": ("pi", {}), "pi_literal": ("pi_literal", {}), "fcfs_random_0": ("fcfs_then_random", {"fcfs_share": 0.0}),
              "fcfs_first_10": ("fcfs_then_random", {"fcfs_share": None})}


def params(level=1, mechanism="fcfs", policy="learned", **extra):
    """Small-scale parameters of a level, with a mechanism and a default policy."""
    p = rescale(load_config(f"configs/level{level}.yaml"), SCALE)
    p.horizon, p.warmup, p.policy = HORIZON, WARMUP, policy
    name, settings = MECHANISMS[mechanism]
    p.mechanism = name
    for key, value in {**settings, **extra}.items():
        setattr(p, key, value)
    if mechanism == "fcfs_first_10":
        p.fcfs_share = 10 / p.expiry_rounds
    return p


def trained(p):
    mech, pols = make_mechanism(p), make_policies(p)
    history = train(p, mech, pols, rounds=ROUNDS, per_round=1, min_rounds=3)
    return mech, pols, len(history)


def outcomes(p, mech, pols, seeds=EVAL):
    return aggregate(evaluate(p, mech, pols, seeds))["mean"]


def check_mechanism(name):
    p = params(mechanism=name)
    mech, pols, rounds = trained(p)
    inst = make_instance(p, 0)
    check_invariants(make_tables(simulate(p, inst, mech, pols, np.random.default_rng(0)), inst, p), inst, p)
    m = outcomes(p, mech, pols)
    ok = 0 <= m["welfare_healthy"] <= 1 and 0 <= m["welfare_unhealthy"] <= 1
    return ok, (f"{rounds} rounds; welfare {m['welfare_healthy']:.3f} / {m['welfare_unhealthy']:.3f}, risky discarded "
                f"{100 * m['discard_risky']:.0f}%, recipient rank {m['recipient_rank_mean']:.1f}; invariants hold")


def check_agent(agent, explorers=0.0):
    policy = {"threshold": "learned", "qlearning": "qlearning", "bandit": "bandit", "value_network": "value_network"}[agent]
    p = params(policy=policy, explorers=explorers if agent != "bandit" else 0.05)
    mech, pols, rounds = trained(p)
    _, o, rows = certify(p, mech, pols, [2000], EVAL)
    one = [r["one_patient"]["mean"] for r in rows]
    group = [r["group_pooled"]["mean"] for r in rows]
    ok = min(one) > -0.02 and 0 <= o["welfare_unhealthy"] <= 1
    return ok, (f"{rounds} rounds; {o['regime']}, welfare {o['welfare_healthy']:.3f} / {o['welfare_unhealthy']:.3f}; "
                f"one-patient gain {one[0]:+.3f} / {one[1]:+.3f}; small group (pooled) {group[0]:+.3f} / {group[1]:+.3f}")


def check_bellman():
    # 500 patients/year and 5 evaluation worlds here: at the small scale a 3% group is about 30 settled
    # patients, and the 95% CI of its gain over 2 worlds is wider than the gain itself
    p = params(level=0, policy="safe_only")
    p = rescale(p, 500)
    p.patient_types[1].policy = "accept_all"                 # AJQ equilibrium 1
    mech, pols = make_mechanism(p), make_policies(p)
    batch = environment_batch(p, mech, pols, [2000, 2001])
    gains = []
    for j in range(2):
        value_policy, value_best = initial_values(batch, j, p, mech)
        gains.append(value_best - value_policy)
    seeds = list(range(5))
    group = small_group_deviation(p, mech, pols, 1, best_response(batch, 1, p, pooled=True), seeds)
    m = outcomes(p, mech, pols, seeds)
    ok = max(gains) < 0.01 and abs(group["mean"]) < max(0.05, group["ci95"])
    return ok, (f"equilibrium 1 at level 0: welfare {m['welfare_healthy']:.3f} / {m['welfare_unhealthy']:.3f} (fluid "
                f"theory 0.800 / 0.480); one-patient gain {gains[0]:+.4f} / {gains[1]:+.4f}; small group of unhealthy "
                f"{group['mean']:+.3f} +- {group['ci95']:.3f}")


def check_predictor():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from kidneysim.predictor import offer_dataset, scores, FEATURES
    p = params()
    mech, pols, _ = trained(p)
    data, _ = offer_dataset(p, mech, pols, [0, 1, 2], 1500, np.random.default_rng(0))
    test = data["world"] == 2
    model = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(data.loc[~test, FEATURES], data.loc[~test, "logged"])
    s = scores(data.loc[test, "logged"], model.predict_proba(data.loc[test, FEATURES])[:, 1], data.loc[test, "weight"])
    return s["auc"] > 0.8, f"{len(data)} offers from 3 worlds; logistic (degree 2), AUC on the held-out world {s['auc']:.3f}"


def check_surrogate():
    from kidneysim.sweep import latin_hypercube, run_config
    from kidneysim.surrogate import Ridge, Constant, cross_validate, kfold_indices, rmse
    sweep = {"base_config": "configs/level0.yaml", "scale": SCALE, "horizon": HORIZON, "warmup": WARMUP,
             "policy": "learned", "train_rounds": 5, "per_round": 1, "eval_seeds": 1}
    bounds = {"eps": (0.05, 1.5), "s": (0.2, 0.6), "r": (0.1, 0.8)}
    rows = [run_config(sweep, x) for x in latin_hypercube(8, bounds, np.random.default_rng(0))]
    X = np.array([[r[k] for k in bounds] for r in rows])
    y = np.array([r["welfare_all"] for r in rows])
    folds = kfold_indices(len(y), 4, np.random.default_rng(0))
    _, ridge = cross_validate(lambda: Ridge(1, 1e-3), X, y, folds, rmse)
    _, const = cross_validate(lambda: Constant(), X, y, folds, rmse)
    return np.isfinite(ridge), (f"8 settings (eps, s, r) at level 0; welfare from {y.min():.3f} to {y.max():.3f}; "
                                f"4-fold CV RMSE: linear ridge {ridge:.4f}, constant {const:.4f}")


def check_nu_spread():
    p = params()
    for t in p.patient_types:
        t.nu_spread = 0.1
    mech, pols, rounds = trained(p)
    m = outcomes(p, mech, pols)
    thirds = [m[f"welfare_unhealthy_nu_{k}"] for k in ("low", "mid", "high")]
    return all(np.isfinite(thirds)), (f"nu spread 0.1: {rounds} rounds; unhealthy welfare by nu third "
                                      + " / ".join(f"{x:.3f}" for x in thirds))


def check_lottery():
    p = params(mechanism="fcfs_first_10", random_batch_size=5)
    mech, pols, rounds = trained(p)
    inst = make_instance(p, 0)
    raw = simulate(p, inst, mech, pols, np.random.default_rng(0))
    check_invariants(make_tables(raw, inst, p), inst, p)
    bound = mech.q + mech.L * (p.expiry_rounds - mech.q)
    m = outcomes(p, mech, pols)
    fcfs = params()
    fm, fp, _ = trained(fcfs)
    rank_fcfs = outcomes(fcfs, fm, fp)["recipient_rank_mean"]
    ok = raw["kidneys"]["n_offers"].max() <= bound and 0 <= m["share_lottery"] <= 1 and np.isnan(
        outcomes(fcfs, fm, fp)["share_lottery"])
    return ok, (f"q = {mech.q}, L = {mech.L}: at most {bound} offers per kidney; share_lottery {m['share_lottery']:.2f}, "
                f"recipient rank {m['recipient_rank_mean']:.1f} (FCFS {rank_fcfs:.1f}), welfare "
                f"{m['welfare_healthy']:.3f} / {m['welfare_unhealthy']:.3f}")


def check_compatibility():
    if importlib.util.find_spec("kidneysim.compatibility") is None:
        return None, "kidneysim/compatibility.py not on this branch (jibril/compatibility not merged): skipped"
    from kidneysim import compatibility                       # noqa: F401  (runs once merged)
    return True, "module imports"


CHECKS = ([("mechanisms", f"mechanism {m}", (lambda m=m: check_mechanism(m))) for m in MECHANISMS]
          + [("agents", f"agent {a}", (lambda a=a: check_agent(a))) for a in ("threshold", "qlearning", "bandit", "value_network")]
          + [("agents", "agent threshold, 5% explorers", lambda: check_agent("threshold", 0.05)),
             ("bellman", "Bellman and small group", check_bellman), ("predictor", "predictor", check_predictor),
             ("surrogate", "surrogate", check_surrogate), ("nu_spread", "nu spread", check_nu_spread),
             ("lottery", "lottery L > 1 and fairness", check_lottery),
             ("compatibility", "compatibility", check_compatibility)])


def main(only):
    print(f"Smoke test: {SCALE} patients/year, horizon {HORIZON:g} (warm-up {WARMUP:g}), at most {ROUNDS} training "
          f"rounds of 1 world, {len(EVAL)} evaluation worlds; level 1 unless stated\n")
    results = []
    for group, name, run in CHECKS:
        if only and group not in only:
            continue
        start = time.time()
        try:
            ok, text = run()
            status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        except Exception as error:                            # report and go on with the next part
            status, text = "FAIL", f"{type(error).__name__}: {error}"
            traceback.print_exc()
        seconds = time.time() - start
        results.append(status)
        print(f"{status:<5}{name:<34}{seconds:>6.0f} s  {text}", flush=True)
    print(f"\n{results.count('PASS')} passed, {results.count('FAIL')} failed, {results.count('SKIP')} skipped")
    return results.count("FAIL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=None,
                        choices=["mechanisms", "agents", "bellman", "predictor", "surrogate", "nu_spread", "lottery",
                                 "compatibility"])
    args = parser.parse_args()
    with recorded_output() as out:
        failed = main(args.only)
    save_result("smoke_all", out.text())
    sys.exit(1 if failed else 0)
