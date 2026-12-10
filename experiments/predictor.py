"""Can a model learn the patients' decisions from logged offers? P(accept | delta, nu, wait, d, risky).

    python experiments/predictor.py                    # level 1, FCFS, 500 patients/year (~5 min)
    python experiments/predictor.py --quick            # fewer worlds and rows (~1 min)

1. Patients learn their rule (LearnedThreshold, level 1, FCFS, from --start).
2. Frozen rules play --worlds new worlds with the offers log; offers after the warm-up are sampled
   per world, stratified by (type, organ): at most --rows-per-cell per cell, uniform within it, with
   a weight that restores the log's own distribution (the same rows for every sigma).
3. For each sigma, labels = accept iff u * kappa(d) + N(0, sigma^2) >= V(wait). Noise is not in the
   engine: it is applied AFTER THE FACT to the logged offers (kidneysim/predictor.py explains what that
   leaves out).
4. Split by world: the last --test-worlds worlds are the test set. Logistic regression (polynomial
   features) and an MLP, hyperparameters by 5-fold CV grouped by world (log-loss).
5. Printed first: the results WITHIN the unhealthy x risky cell, the only cell where wait and d
   decide, next to the ceiling (the rule with the known noise, Phi((value - V) / sigma), the best
   any model can do). Then the data and each world's regime, then per sigma: within-cell results
   of every cell, the overall test AUC and log-loss (weighted as in the log, and on the stratified
   sample) next to the majority baseline and the noise-free rule (the oracle, 0/1), and feature
   importance by permutation on the test worlds. The overall AUC is driven by type and organ.
Output saved in results/predictor/ (output.save_result).
"""
import argparse
import sys
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train
from kidneysim.output import recorded_output, save_result
from kidneysim.predictor import (FEATURES, offer_dataset, noisy_labels, rule_probability, split_by_world,
                                 scores, make_models, fit_model, permutation_importance)

STARTS = {"accept": "learned", "refuse": "learned_selective"}
parser = argparse.ArgumentParser()
parser.add_argument("--sigmas", nargs="+", type=float, default=[0.0, 0.05, 0.1])
parser.add_argument("--start", choices=list(STARTS), default="accept")
parser.add_argument("--scale", type=int, default=500, help="patients per year")
parser.add_argument("--worlds", type=int, default=10, help="worlds simulated with the frozen rules")
parser.add_argument("--test-worlds", type=int, default=2, help="the last ones are the test set")
parser.add_argument("--rows-per-cell", type=int, default=5000,
                    help="offers kept per world and (type, organ) cell")
parser.add_argument("--quick", action="store_true", help="7 worlds, 1500 rows per cell")
args = parser.parse_args()
if args.quick:
    args.worlds, args.rows_per_cell = 7, 1500
IMPORTANCE = {"delta": ["delta"], "nu": ["nu"], "type (delta and nu)": ["delta", "nu"],
              "wait": ["wait"], "d": ["d"], "risky": ["risky"]}


def describe(search):
    """Chosen hyperparameters, short."""
    return ", ".join(f"{k.split('__')[1]} {v}" for k, v in search.best_params_.items())


def cell_mask(data, t, risky):
    """Rows of one (type, organ) cell."""
    return ((data["delta"] == t.delta) & (data["risky"] == risky)).to_numpy()


def run():
    p = rescale(load_config("configs/level1.yaml"), args.scale)
    p.policy = STARTS[args.start]
    mech, pols = make_mechanism(p), make_policies(p)
    rounds = len(train(p, mech, pols, rounds=30, per_round=2))
    worlds = list(range(args.worlds))
    test_worlds = worlds[-args.test_worlds:]
    data, per_world = offer_dataset(p, mech, pols, worlds, args.rows_per_cell, np.random.default_rng(0))
    test = split_by_world(data["world"], test_worlds)
    X, worlds_of, w = data[FEATURES], data["world"].to_numpy(), data["weight"].to_numpy()
    cells = [(t, risky, f"{t.name}, {organ}") for t in p.patient_types for risky, organ in [(0.0, "safe"), (1.0, "risky")]]
    names = ["majority baseline", "logistic", "mlp", "noise-free rule (oracle)", "rule + known noise"]

    results = {}
    for sigma in args.sigmas:
        y = noisy_labels(data, sigma, np.random.default_rng(int(1000 * sigma) + 1))
        fitted, prob = {}, {}
        for name, (model, grid) in make_models().items():
            fitted[name] = fit_model(model, grid, X[~test], y[~test], worlds_of[~test])
            prob[name] = fitted[name].predict_proba(X[test])[:, 1]
        prob["noise-free rule (oracle)"] = rule_probability(data[test], 0.0)
        prob["rule + known noise"] = rule_probability(data[test], sigma)
        results[sigma] = (y, fitted, prob)

    def within(sigma, t, risky):
        """Test scores of every predictor inside one cell, weighted as in the log; the baseline
        is the cell's own training accept rate."""
        y, _, prob = results[sigma]
        cell = cell_mask(data, t, risky)
        c, yc, wc = cell[test], y[test][cell[test]], w[test][cell[test]]
        if c.sum() == 0:
            return None
        rate = np.average(y[~test][cell[~test]], weights=w[~test][cell[~test]])
        out = {"majority baseline": scores(yc, np.full(c.sum(), rate), wc)}
        out.update({n: scores(yc, prob[n][c], wc) for n in names[1:]})
        return c.sum(), 100 * np.average(yc, weights=wc), out

    unhealthy = p.patient_types[1]
    print(f"HEADLINE: unhealthy patients x risky kidneys (test worlds), the only cell where wait and d "
          f"decide: AUC / log-loss")
    print(f"    {'sigma':>6s} {'rows':>6s} {'accept':>7s} " + " ".join(f"{n[:22]:>22s}" for n in names))
    for sigma in args.sigmas:
        n, rate, out = within(sigma, unhealthy, 1.0)
        print(f"    {sigma:6.2f} {n:6d} {rate:6.1f}% " + " ".join(
            f"{out[k]['auc']:13.4f} / {out[k]['log_loss']:6.4f}" for k in names))
    overall = [scores(results[s][0][test], results[s][2][n], w[test])["auc"] for s in args.sigmas for n in ("logistic", "mlp")]
    print(f"    'rule + known noise' is the ceiling: no model can do better. The OVERALL test AUC of the models "
          f"({min(overall):.4f} to {max(overall):.4f}, below) is driven by type and organ: healthy patients "
          f"decline every risky kidney and accept every fresh safe one, and those offers are 99% of the log.")

    print(f"\nLevel 1, FCFS, {args.scale} patients/year: threshold rules learned from start "
          f"'{args.start}' in {rounds} rounds")
    for t, pol in zip(p.patient_types, pols):
        print(f"    {t.name:9s} (delta {t.delta}, nu {t.nu}): V(wait) at 0, 0.5, 1, 1.5 years = "
              + ", ".join(f"{v:.3f}" for v in pol.value(np.array([0.0, 0.5, 1.0, 1.5]))))
    print(f"\nData: {len(data)} offers sampled after the warm-up (at most {args.rows_per_cell} per world and "
          f"(type, organ) cell); training worlds {worlds[:-args.test_worlds]} ({(~test).sum()} rows), "
          f"test worlds {test_worlds} ({test.sum()} rows)")
    print(f"    {'cell':18s} {'offers in the log':>18s} {'share':>7s} {'sampled':>8s} {'accepted':>9s}")
    for t, risky, label in cells:
        cell = cell_mask(data, t, risky)
        accepted = f"{100 * np.average(data['logged'][cell], weights=w[cell]):8.1f}%" if cell.any() else f"{'-':>9s}"
        print(f"    {label:18s} {w[cell].sum():18.0f} {100 * w[cell].sum() / w.sum():6.2f}% {cell.sum():8d} {accepted}")
    print(f"    d from 0 to {data['d'].max()}, wait from 0 to {data['wait'].max():.2f} years. delta and nu are fixed "
          f"by the type (2 types): they carry the same information, so their separate importances cannot be "
          f"told apart.")
    same = (noisy_labels(data, 0.0, np.random.default_rng(0)) == data["logged"]).mean()
    print(f"    check: the rule with sigma = 0 reproduces the logged decisions on {100 * same:.2f}% of offers")

    print("\nEach world (whole log after the warm-up; regime congested if more than half the risky kidneys "
          "are discarded):")
    print(f"    {'world':>5s} {'set':>5s} {'regime':>12s} {'risky discarded':>16s} {'T_safe':>7s} {'T_risky':>8s} "
          f"{'unhealthy accept risky':>23s} {'welfare healthy':>16s} {'unhealthy':>10s}")
    for _, r in per_world.iterrows():
        regime = "congested" if r["discard_risky"] > 0.5 else "uncongested"
        print(f"    {int(r['world']):5d} {'test' if r['world'] in test_worlds else 'train':>5s} {regime:>12s} "
              f"{100 * r['discard_risky']:15.1f}% {r['wait_safe']:7.3f} {r['wait_risky']:8.3f} "
              f"{100 * r['accept_unhealthy_risky']:22.1f}% {r['welfare_healthy']:16.3f} {r['welfare_unhealthy']:10.3f}")
    print(f"    the offers of the training worlds vs the test worlds: unhealthy accept "
          f"{100 * per_world['accept_unhealthy_risky'][:-args.test_worlds].mean():.1f}% vs "
          f"{100 * per_world['accept_unhealthy_risky'][-args.test_worlds:].mean():.1f}% of their risky offers "
          f"(mean over worlds)")

    for sigma in args.sigmas:
        y, fitted, prob = results[sigma]
        y_train, y_test, w_test = y[~test], y[test], w[test]
        rate_log = np.average(y_train, weights=w[~test])
        print(f"\n=== sigma = {sigma} (noise added after the fact) ===")
        print("    test AUC / log-loss within each (type, organ) cell, i.e. from wait and d only (weighted as in "
              "the log; baseline = the cell's training accept rate):")
        print(f"    {'cell':18s} {'rows':>6s} {'accept':>7s} " + " ".join(f"{n[:22]:>22s}" for n in names))
        for t, risky, label in cells:
            r = within(sigma, t, risky)
            if r is not None:
                print(f"    {label:18s} {r[0]:6d} {r[1]:6.1f}% " + " ".join(
                    f"{r[2][k]['auc']:13.4f} / {r[2][k]['log_loss']:6.4f}" for k in names))
        print("    (nan: only one decision occurs in that cell)")

        print("    overall test set (DRIVEN BY TYPE AND ORGAN, see the headline):")
        print(f"    {'':66s} {'weighted as in the log':>24s}   {'stratified sample':>22s}")
        print(f"    {'model':25s} {'chosen hyperparameters':40s} {'AUC':>9s} {'log-loss':>10s} {'CV log-loss':>12s} "
              f"{'AUC':>8s} {'log-loss':>10s}")
        for name in names:
            if name == "majority baseline":
                how, prob_log, prob_strat, cv = ("constant training accept rate", np.full(test.sum(), rate_log),
                                                 np.full(test.sum(), y_train.mean()), None)
            elif name in fitted:
                how, prob_log, prob_strat, cv = describe(fitted[name]), prob[name], prob[name], -fitted[name].best_score_
            else:
                how = ("accept iff u kappa(d) >= V(wait)" if name.startswith("noise-free")
                       else "Phi((u kappa(d) - V(wait)) / sigma)")
                prob_log, prob_strat, cv = prob[name], prob[name], None
            a, b = scores(y_test, prob_log, w_test), scores(y_test, prob_strat)
            cv_text = f"{cv:.4f}" if cv is not None else ""
            print(f"    {name:25s} {how:40s} {a['auc']:9.4f} {a['log_loss']:10.4f} {cv_text:>12s} "
                  f"{b['auc']:8.4f} {b['log_loss']:10.4f}")
        print("    (CV log-loss: on the stratified training sample, 5 folds by world. Log-loss clipped at 1e-15:"
              " a 0/1 rule pays about 34.5 per wrong decision)")

        print("    feature importance on the test worlds (shuffle the feature across rows, 3 repeats):")
        print(f"    {'':22s} " + " ".join(f"{name:>38s}" for name in fitted))
        print(f"    {'feature':22s} " + " ".join(f"{'AUC drop, log':>14s} {'AUC drop, strat':>15s} {'+ log-loss':>7s}"
                                                 for _ in fitted))
        tables = {}
        for name, search in fitted.items():
            predict = lambda Z, s=search: s.predict_proba(Z)[:, 1]
            tables[name] = (permutation_importance(predict, X[test], y_test, IMPORTANCE, np.random.default_rng(0), w_test),
                            permutation_importance(predict, X[test], y_test, IMPORTANCE, np.random.default_rng(0)))
        for i, feature in enumerate(IMPORTANCE):
            print(f"    {feature:22s} " + " ".join(
                f"{log['auc_drop'][i]:14.4f} {strat['auc_drop'][i]:15.4f} {strat['log_loss_rise'][i]:10.4f}"
                for log, strat in tables.values()))
        print("    (log: weighted as in the log; strat: the stratified sample; + log-loss: rise on the stratified sample)")


with recorded_output() as out:
    run()
save_result(f"level1_{args.start}_scale{args.scale}" + ("_quick" if args.quick else ""), out.text())
