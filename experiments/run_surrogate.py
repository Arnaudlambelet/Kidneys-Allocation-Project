"""Step 2 of the surrogate: learn "inputs -> outcomes" from the sweep, then search the best setting.

    python experiments/run_sweep.py --config configs/sweep_level1.yaml      # first: the data
    python experiments/run_surrogate.py --config configs/sweep_level1.yaml  # then: this script
    python experiments/run_surrogate.py --no-verify     # level 0, without re-running the simulator

What it prints:
  1. for each outcome: baseline (predict the mean) vs polynomial ridge vs kernel ridge, chosen
     by k-fold cross-validation, and the error on a held-out test set;
  2. the same for the patients' decisions (logistic regression vs majority class);
  3. the best setting of the design input (e.g. eps) according to the surrogate. "Best" is the
     SMALLEST value within `plateau_tol` of the maximum: beyond it nothing improves, so there is
     no reason to tolerate more declines. Then a check in the real simulator.
Figures are saved in results/, named after the sweep (e.g. results/sweep_level1_degree.png).
"""
import argparse
import sys
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, ".")
from kidneysim.surrogate import (Ridge, KernelRidge, Logistic, Constant, Transformed, choose_by_cv,
                                 kfold_indices, cross_validate, rmse, r2, error_rate, pareto_front)
from kidneysim.sweep import latin_hypercube, run_config

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
# outcomes that are shares or utilities in [0, 1]: predictions are clipped to that range
SHARES = {"welfare_all", "welfare_healthy", "welfare_unhealthy", "discard", "kappa_risky"}
# diverging: orange (worse) - neutral grey - blue (better)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#b4501c", "#f47230", "#ececec", "#257de0", "#0f4a96"])
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#1b64be", "#0e3d7e"])


def split(n, test_share, rng):
    """Indices of a training set and of a held-out test set."""
    order = rng.permutation(n)
    n_test = int(round(test_share * n))
    return order[n_test:], order[:n_test]


def wrap(model_class, sweep, inputs):
    """model_class(param, lam), fed the transformed inputs listed under `transforms` in the YAML."""
    tr = {inputs.index(k): f for k, f in (sweep.get("transforms") or {}).items()}
    return (lambda a, b: Transformed(model_class(a, b), tr)) if tr else model_class


def fit_targets(df, sweep, inputs, train, test, rng):
    """For each continuous outcome, compare three models by k-fold CV on the training set:
    the mean (baseline), ridge on polynomial features, and kernel ridge (RBF). The model
    with the lowest CV error is kept, then evaluated once on the held-out test set.
    Returns {target: chosen model refitted on ALL data} and the polynomial CV tables (plots)."""
    folds = kfold_indices(len(train), sweep["folds"], rng)
    X = df[inputs].values
    models, tables = {}, {}
    print(f"\n1. Outcomes ({sweep['folds']}-fold CV on {len(train)} configurations, "
          f"test on {len(test)} held out). Error = RMSE.\n")
    print(f"{'outcome':<19}{'baseline':>10}{'poly ridge':>12}{'kernel ridge':>14}"
          f"{'  chosen':<26}{'test RMSE':>10}{'test R2':>9}")
    for target in sweep["targets"]:
        y = df[target].values
        _, base_cv = cross_validate(Constant, X[train], y[train], folds, rmse)
        R, K = wrap(Ridge, sweep, inputs), wrap(KernelRidge, sweep, inputs)
        (deg, lam), table = choose_by_cv(R, X[train], y[train], sweep["degrees"],
                                         sweep["lambdas"], folds, rmse)
        (gam, klam), ktable = choose_by_cv(K, X[train], y[train], sweep["gammas"],
                                           sweep["lambdas"], folds, rmse)
        poly_cv, kern_cv = min(r["val"] for r in table), min(r["val"] for r in ktable)
        if kern_cv < poly_cv:
            make, name = (lambda: K(gam, klam)), f"kernel g={gam:g} l={klam:.0e}"
        else:
            make, name = (lambda: R(deg, lam)), f"poly d={deg} l={lam:.0e}"
        pred = make().fit(X[train], y[train]).predict(X[test])
        if target in SHARES:
            pred = np.clip(pred, 0, 1)
        print(f"{target:<19}{base_cv:>10.4f}{poly_cv:>12.4f}{kern_cv:>14.4f}  {name:<24}"
              f"{rmse(y[test], pred):>10.4f}{r2(y[test], pred):>9.3f}")
        models[target] = make().fit(X, y)          # final model: all the data
        tables[target] = table
    print("(baseline, poly ridge, kernel ridge = CV RMSE; chosen = lowest CV; test = held out, used once)")
    return models, tables


def fit_decisions(df, sweep, inputs, train, test, rng):
    """Logistic regression per yes/no decision (does this type accept risky kidneys?)."""
    folds = kfold_indices(len(train), sweep["folds"], rng)
    X = df[inputs].values
    models = {}
    print(f"\n2. Patients' learned decisions: logistic regression vs majority class\n")
    print(f"{'decision':<28}{'share yes':>10}{'degree':>7}{'lambda':>9}{'test error':>12}{'baseline error':>16}")
    for target in sweep["decisions"]:
        y = df[target].values
        if y[train].min() == y[train].max():
            print(f"{target:<28}{y.mean():>10.2f}   always the same answer: nothing to learn")
            models[target] = Constant(classify=True).fit(X, y)
            continue
        L = wrap(Logistic, sweep, inputs)
        (deg, lam), _ = choose_by_cv(L, X[train], y[train], sweep["degrees"],
                                     sweep["lambdas"], folds, error_rate)
        model = L(deg, lam).fit(X[train], y[train])
        base = Constant(classify=True).fit(X[train], y[train])
        print(f"{target:<28}{y.mean():>10.2f}{deg:>7}{lam:>9.0e}"
              f"{error_rate(y[test], model.predict(X[test])):>12.3f}"
              f"{error_rate(y[test], base.predict(X[test])):>16.3f}")
        models[target] = L(deg, lam).fit(X, y)
    return models


def search(models, sweep, inputs, rng):
    """Predict every outcome on many candidate settings of the design inputs (context fixed)."""
    bounds = {k: tuple(sweep["inputs"][k]) for k in sweep["design"]}
    cands = pd.DataFrame(latin_hypercube(sweep["n_candidates"], bounds, rng))
    for name, value in sweep["context"].items():
        cands[name] = value
    X = cands[inputs].values
    for target, model in models.items():
        cands[target] = predict(model, target, X)
    return cands


def predict(model, target, X):
    """Model prediction, clipped to [0, 1] for shares and utilities."""
    y = model.predict(X)
    return np.clip(y, 0, 1) if target in SHARES else y


def plateau_best(cands, sweep):
    """Best setting. With one design input: the smallest value whose predicted objective is
    within plateau_tol of the maximum (if the curve is flat, more is not better). Otherwise:
    the maximum."""
    goal = sweep["objective"]
    top = cands[goal].max()
    if len(sweep["design"]) == 1 and sweep.get("plateau_tol"):
        good = cands[cands[goal] >= top - sweep["plateau_tol"]]
        return good.loc[good[sweep["design"][0]].idxmin()]
    return cands.loc[cands[goal].idxmax()]


def show_search(cands, sweep):
    """Best setting for the objective, and the Pareto front between the patient types."""
    goal = sweep["objective"]
    best_max, best = cands.loc[cands[goal].idxmax()], plateau_best(cands, sweep)
    context = ", ".join(f"{k} = {v}" for k, v in sweep["context"].items())
    show = lambda row: ", ".join(f"{k} = {row[k]:.3f}" for k in sweep["design"])
    print(f"\n3. Search over {len(cands)} candidate settings of {sweep['design']} ({context})\n")
    print(f"highest predicted {goal}: {show(best_max)} -> {best_max[goal]:.3f}")
    print(f"best (smallest within {sweep.get('plateau_tol', 0)} of it): {show(best)} -> {best[goal]:.3f}, "
          f"discard {100 * best['discard']:.1f}%")
    front = cands[pareto_front(cands[sweep["pareto"]].values)].sort_values(sweep["design"][0])
    print(f"Pareto front between {sweep['pareto']}: {len(front)} settings")
    cols = sweep["design"] + sweep["pareto"] + ["discard"]
    print(front[cols].iloc[np.linspace(0, len(front) - 1, min(len(front), 6)).astype(int)]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return best


def verify(cands, best, sweep, inputs, models):
    """Re-run the real simulator (patients re-learn) on: the best setting, a few settings
    spread over the design range, and the paper's setting. Prediction vs truth."""
    goal, cols = sweep["objective"], [sweep["objective"]] + sweep["pareto"] + ["discard"]
    first = sweep["design"][0]
    spread = cands.sort_values(first).iloc[
        np.linspace(0, len(cands) - 1, sweep["n_verify"]).astype(int)]
    ref = pd.DataFrame([{**sweep["context"], **sweep["reference"]}])
    for target, model in models.items():
        ref[target] = predict(model, target, ref[inputs].values)
    rows = [(best, "best")] + [(r, "") for _, r in spread.iterrows()] + [(ref.iloc[0], "paper")]

    print("\nCheck in the real simulator (patients re-learn for each setting): predicted / simulated")
    print(f"{'setting':<22}" + "".join(f"{c:>22}" for c in cols))
    errors = []
    for row, tag in rows:
        x = {k: float(row[k]) for k in inputs}
        sim = run_config(sweep, x)
        label = ", ".join(f"{k} = {x[k]:.2f}" for k in sweep["design"]) + (f" ({tag})" if tag else "")
        print(f"{label:<22}" + "".join(f"{row[c]:>13.3f} / {sim[c]:.3f}" for c in cols))
        errors.append(row[goal] - sim[goal])
    print(f"mean |error| on {goal}: {np.mean(np.abs(errors)):.3f}")


def grid_frame(sweep, inputs, values):
    """DataFrame of inputs: `values` for some of them, the context (or the range middle) for the rest."""
    grid = pd.DataFrame(values)
    for k in inputs:
        if k not in grid:
            low, high = sweep["inputs"][k]
            grid[k] = sweep["context"].get(k, (low + high) / 2)
    return grid


def figures(df, sweep, inputs, tables, models, name):
    """Under/overfitting curve, regime map, welfare along the design input, best eps vs context."""
    goal, saved = sweep["objective"], []

    def save(fig, what):
        path = f"results/{name}_{what}.png"
        fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
        saved.append(path)

    # (a) training and validation error vs polynomial degree (best lambda per degree)
    t = pd.DataFrame(tables[goal])
    best = t.loc[t.groupby("param").val.idxmin()]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(best.param, best.train, "-o", color=BLUE, lw=2, ms=6, label="training (CV)")
    ax.plot(best.param, best.val, "-o", color=ORANGE, lw=2, ms=6, label="validation (CV)")
    ax.set(xlabel="polynomial degree", ylabel=f"RMSE of {goal}",
           title=f"Polynomial ridge for {goal}", xticks=sweep["degrees"])
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    save(fig, "degree")

    # (b) regime map over the two `map` inputs: predicted discards + decision boundaries
    xa, ya = sweep["map"]
    a = np.linspace(*sweep["inputs"][xa], 200)
    b = np.linspace(*sweep["inputs"][ya], 200)
    A, B = np.meshgrid(a, b)
    X = grid_frame(sweep, inputs, {xa: A.ravel(), ya: B.ravel()})[inputs].values
    fig, ax = plt.subplots(figsize=(5.5, 4))
    disc = predict(models["discard"], "discard", X).reshape(A.shape)
    im = ax.pcolormesh(A, B, 100 * disc, cmap=BLUES, shading="auto", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, label="risky kidneys discarded (%, predicted)")
    for dec, style in zip(sweep["decisions"], ["-", "--", ":"]):
        if hasattr(models.get(dec), "predict_proba"):
            P = models[dec].predict_proba(X).reshape(A.shape)
            if P.min() < 0.5 < P.max():
                cs = ax.contour(A, B, P, levels=[0.5], colors="black", linestyles=style, linewidths=1.5)
                ax.clabel(cs, fmt={0.5: dec.replace("_", " ")}, fontsize=7)
    others = [k for k in inputs if k not in (xa, ya)]
    near = np.ones(len(df), bool)
    for k in others:     # show the simulated points close to the context of the hidden inputs
        mid = grid_frame(sweep, inputs, {xa: [0], ya: [0]})[k][0]
        near &= (df[k] - mid).abs().values < 0.05 * np.ptp(sweep["inputs"][k])
    ax.scatter(df.loc[near, xa], df.loc[near, ya], s=12, c="white", edgecolors="black",
               linewidths=0.6, label="simulated settings")
    if xa == "eps":
        ax.axvline(0.46, color=GREY, lw=1)
        ax.text(0.47, b[-1], " AJQ eps", fontsize=7, va="top")
    fixed = ", ".join(f"{k} = {sweep['context'][k]}" for k in others if k in sweep["context"])
    ax.set(xlabel=xa, ylabel=ya, title="Predicted regime" + (f" ({fixed})" if fixed else ""))
    ax.legend(loc="lower right", fontsize=7, frameon=True)
    save(fig, "regime_map")

    if len(sweep["design"]) != 1:
        return saved
    design = sweep["design"][0]
    xs = np.linspace(*sweep["inputs"][design], 300)

    # (c) welfare along the design input, for each patient type (context fixed)
    X = grid_frame(sweep, inputs, {design: xs})[inputs].values
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for target, color in [("welfare_healthy", BLUE), ("welfare_unhealthy", ORANGE), ("welfare_all", "black")]:
        ax.plot(xs, predict(models[target], target, X), color=color, lw=2, label=target.replace("welfare_", ""))
    ax.set(xlabel=design, ylabel="welfare (mean utility, predicted)",
           title=f"Welfare vs {design} ({', '.join(f'{k}={v}' for k, v in sweep['context'].items())})")
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    save(fig, "objective")

    # (d) gain map: predicted objective minus its value at the paper's setting, at the same
    # value of the other map input (e.g. for each eta: is a smaller or larger eps better?)
    if sweep.get("gain_map") and design in (xa, ya):
        other = ya if design == xa else xa
        A, B = np.meshgrid(np.linspace(*sweep["inputs"][xa], 200), np.linspace(*sweep["inputs"][ya], 200))
        X = grid_frame(sweep, inputs, {xa: A.ravel(), ya: B.ravel()})
        R = X.copy()
        R[design] = sweep["reference"][design]
        gain = (predict(models[goal], goal, X[inputs].values)
                - predict(models[goal], goal, R[inputs].values)).reshape(A.shape)
        lim = np.abs(gain).max()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        im = ax.pcolormesh(A, B, gain, cmap=DIVERGING, shading="auto", vmin=-lim, vmax=lim)
        fig.colorbar(im, ax=ax, label=f"predicted gain in {goal} vs {design} = {sweep['reference'][design]}")
        ax.scatter(df[xa], df[ya], s=8, c="white", edgecolors="black", linewidths=0.5)
        ax.set(xlabel=xa, ylabel=ya, title=f"Where changing {design} helps (blue) or hurts (orange)")
        save(fig, "gain_map")
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sweep_level0.yaml")
    parser.add_argument("--no-verify", action="store_true", help="do not re-run the simulator")
    args = parser.parse_args()
    with open(args.config) as f:
        sweep = yaml.safe_load(f)
    name = args.config.split("/")[-1].replace(".yaml", "")
    inputs = list(sweep["inputs"])
    df = pd.read_csv(sweep["output"]).dropna(subset=sweep["targets"]).reset_index(drop=True)
    # regime: is the list congested (most risky kidneys discarded)? A yes/no question,
    # easier to learn than the discard rate itself, which jumps between ~0% and ~100%
    df["congested"] = (df["discard"] > 0.5).astype(float)
    rng = np.random.default_rng(0)
    train, test = split(len(df), sweep["test_share"], rng)

    models, tables = fit_targets(df, sweep, inputs, train, test, rng)
    models.update(fit_decisions(df, sweep, inputs, train, test, rng))
    cands = search(models, sweep, inputs, rng)
    best = show_search(cands, sweep)
    if not args.no_verify:
        verify(cands, best, sweep, inputs, models)
    saved = figures(df, sweep, inputs, tables, models, name)
    print("\nfigures saved: " + ", ".join(saved))


if __name__ == "__main__":
    main()
