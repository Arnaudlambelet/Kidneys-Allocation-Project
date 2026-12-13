"""Surrogate and planner study: which mechanism (and which lottery m / batch k) is best in which market,
when patients re-learn their strategy under every mechanism (adaptive planner) or keep the strategy they
learned before (naive planner).

    python experiments/planner.py --jobs      # contexts and one job file per wave in results/planner/
    python experiments/planner.py --report    # surrogates, best mechanism per context, REPORT.md
    python experiments/planner.py --verify-jobs   # 5 new contexts: the predicted best design and FCFS, 3 seeds

Yearly variability (same study, separate folder): the same three commands with
    --out planner_var --kidney-rate-sd 0.2 --patient-share-sd 0.3
add these two arguments to every cell (kidney supply and patient mix drawn again each calendar year,
see configs/base.yaml) and use results/planner_var/. Both sd are free: any other value works, and 0
(the default) gives exactly the cells of the study without variability.

Every job is one cell of experiments/scenarios.py (--out planner), so the study is resumable and every
cell is saved like the other grids. Design of the study:
  - contexts: a Latin hypercube of N_POINTS points over the unhealthy share, the risky share
    r / (s + r), the total supply s + r and epsilon (log scale), with eta_paper = 1 and the level-1
    deltas fixed (biology, studied in the eps x eta grid); each point also draws the lottery's m
    (patients in FCFS order before the random part) and the batch size k, used by their own mechanism;
  - agents: Arnaud's best-response Q-learning (main), then the threshold learner and the bandit;
    start accept, each agent's default exploration, the same everywhere;
  - waves, most important first: naive planner (40 points), best response in 3 waves of 40 points
    (all 7 mechanisms on the same points), replications (10 points, 2 more seeds and start refuse),
    then threshold and bandit (the first 40 points);
  - the surrogate models the GAIN over FCFS in the same context (welfare of all, of the unhealthy; the
    risky discards and the congested regime as levels), one model per mechanism, fitted on one row per
    context point (training seed 1000, start accept), so cross-validation folds are contexts; a
    mechanism "wins" a context only if its predicted gain beats the runner-up by more than the
    cross-validation error.
"""
import argparse
import glob
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from kidneysim.sweep import latin_hypercube
from kidneysim.surrogate import Ridge, Logistic, choose_by_cv, rmse, r2, error_rate
from kidneysim.output import recorded_output, save_result

N_POINTS, SEED = 120, 2026
LAMBDA_P = 500                       # patients per year (expiry rounds = eps * LAMBDA_P)
BOUNDS = {"unhealthy": (0.1, 0.9), "risky": (0.1, 0.9), "sr": (0.4, 1.2),
          "log_eps": (np.log(0.02), np.log(0.5)), "m": (0, 50), "k": (1, 30)}
CONTEXT = ["unhealthy", "risky", "sr", "log_eps"]
MECHANISMS = ["fcfs", "batch", "oracle", "predictor", "pi", "fcfs_random_0", "lottery"]
AGENTS = {"best_response": "--agent qlearning --qlearning-target best_response",
          "threshold": "--agent threshold", "bandit": "--agent bandit"}
NAIVE_M, NAIVE_K = [0, 10, 25, 50], [1, 10, 30]
WAVE = 40                            # context points per wave
REPLICATED = 10                      # points replicated with more seeds and start refuse
MIN_ROWS = 15                        # rows needed before a surrogate is fitted

parser = argparse.ArgumentParser()
parser.add_argument("--jobs", action="store_true")
parser.add_argument("--report", action="store_true")
parser.add_argument("--verify-jobs", action="store_true")
parser.add_argument("--out", default="planner", help="results/<out>/ (cells, jobs and report)")
parser.add_argument("--kidney-rate-sd", type=float, default=0.0,
                    help="yearly kidney-supply variability passed to every cell (0 = constant)")
parser.add_argument("--patient-share-sd", type=float, default=0.0,
                    help="yearly patient-mix variability passed to every cell (0 = constant)")
args = parser.parse_args()
OUT = Path("results") / args.out


def contexts():
    """The context points (rounded so cell names stay short), one row per point."""
    rng = np.random.default_rng(SEED)
    t = pd.DataFrame(latin_hypercube(N_POINTS, BOUNDS, rng))
    t["eps"] = np.exp(t.pop("log_eps")).round(3)
    for c in ["unhealthy", "risky", "sr"]:
        t[c] = t[c].round(3)
    t["m"], t["k"] = t["m"].round().astype(int), t["k"].round().astype(int)
    t.insert(0, "point", range(N_POINTS))
    return t


def expiry(eps):
    return int(round(eps * LAMBDA_P))


def context_args(c):
    return (f"--eps {c.eps:g} --eta-paper 1 --sr {c.sr:g} --risky-share {c.risky:g} "
            f"--unhealthy-share {c.unhealthy:g} --out {args.out}"
            + (f" --kidney-rate-sd {args.kidney_rate_sd:g}" if args.kidney_rate_sd > 0 else "")
            + (f" --patient-share-sd {args.patient_share_sd:g}" if args.patient_share_sd > 0 else ""))


def mechanism_args(name, m=None, k=None):
    """scenarios.py arguments and label of a mechanism (lottery: first m patients in FCFS order)."""
    if name == "batch":
        return f"--mechanism batch --batch-size {k}", f"batch{k}"
    if name == "lottery":
        return f"--mechanism fcfs_first --fcfs-first {m}", f"fcfs_first_{m}"
    return f"--mechanism {name}", name


def lottery_m(m, c):
    """m is at most the offer budget (m = budget is FCFS); None when it equals it."""
    return None if m >= expiry(c.eps) else int(m)


def job(c, agent, mech, extra=""):
    return f"{context_args(c)} {mech} {AGENTS[agent]} {extra}".strip()


def make_jobs():
    OUT.mkdir(parents=True, exist_ok=True)
    pts = contexts()
    pts.to_csv(OUT / "contexts.csv", index=False)
    first = list(pts.itertuples())[:WAVE]
    waves = {}
    # 0. naive planner. (a) train under FCFS, the lottery m = 10 and the batch k = 10; (b) freeze those
    # strategies and evaluate them under the other designs; (c) re-learn at the same designs (adaptive)
    train, frozen, adaptive = [], [], []
    for c in first:
        m10 = lottery_m(10, c)
        train.append(job(c, "best_response", "--mechanism fcfs"))
        train.append(job(c, "best_response", mechanism_args("batch", k=10)[0]))
        if m10 is not None:
            train.append(job(c, "best_response", mechanism_args("lottery", m=m10)[0]))
        designs = ([mechanism_args("batch", k=k) for k in NAIVE_K if k != 1]
                   + [mechanism_args(n) for n in ["oracle", "predictor", "pi"]]
                   + [mechanism_args("lottery", m=lottery_m(m, c)) for m in NAIVE_M if lottery_m(m, c) is not None])
        frozen += [job(c, "best_response", a, "--no-checks --frozen-from fcfs") for a, _ in designs]
        if m10 is not None:
            frozen += [job(c, "best_response", mechanism_args("lottery", m=lottery_m(m, c))[0],
                           f"--no-checks --frozen-from fcfs_first_{m10}")
                       for m in NAIVE_M if m != 10 and lottery_m(m, c) is not None]
        frozen += [job(c, "best_response", mechanism_args("batch", k=k)[0], "--no-checks --frozen-from batch10")
                   for k in NAIVE_K if k != 10]
        adaptive += [job(c, "best_response", mechanism_args("lottery", m=lottery_m(m, c))[0])
                     for m in NAIVE_M if m != 10 and lottery_m(m, c) is not None]
        adaptive += [job(c, "best_response", mechanism_args("batch", k=k)[0]) for k in (1, 30)]   # k = 1: FCFS
    waves["0a_naive_train"], waves["0b_naive_frozen"], waves["0c_naive_adaptive"] = train, frozen, adaptive
    # 1-3. best response, all 7 mechanisms on the same 40 points per wave
    for w in range(3):
        cells = []
        for c in list(pts.itertuples())[w * WAVE:(w + 1) * WAVE]:
            cells += [job(c, "best_response", a) for a in design_args(c)]
        waves[f"{w + 1}_best_response"] = cells
    # 4. replications: simulation noise and the start
    cells = []
    for c in first[:REPLICATED]:
        for a in design_args(c):
            cells += [job(c, "best_response", a, f"--train-seed {s}") for s in (3000, 5000)]
            cells.append(job(c, "best_response", a, "--start refuse"))
    waves["4_replications"] = cells
    # 5-6. the other agents on the first 40 points
    for i, agent in enumerate(["threshold", "bandit"]):
        waves[f"{6 + i}_{agent}"] = [job(c, agent, a) for c in first for a in design_args(c)]
    for name, cells in waves.items():
        (OUT / f"jobs_{name}.txt").write_text("\n".join(cells) + "\n")
        print(f"jobs_{name}.txt: {len(cells)} cells")


def design_args(c):
    """The 7 mechanisms at this point (lottery m and batch k from the hypercube)."""
    out = []
    for name in MECHANISMS:
        if name == "lottery":
            m = lottery_m(c.m, c)
            out.append(mechanism_args("lottery", m=m)[0] if m is not None else "--mechanism fcfs")
        else:
            out.append(mechanism_args(name, k=c.k)[0])
    return list(dict.fromkeys(out))           # no duplicate (lottery m >= budget is FCFS)


# ---------------------------------------------------------------- report

def load_cells():
    """Every saved cell of the study, with its context point, agent, mechanism family and design."""
    files = [f for f in glob.glob(str(OUT / "*.csv")) if not Path(f).stem.startswith(("contexts", "report"))]
    if not files:
        return pd.DataFrame()
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = t.drop_duplicates("cell", keep="last")
    pts = contexts()
    key = lambda d: d[["unhealthy", "risky", "sr", "eps"]].round(3).astype(str).agg("|".join, axis=1)
    t = t.rename(columns={"unhealthy_share": "unhealthy", "risky_share": "risky"})
    t["point"] = key(t).map(dict(zip(key(pts), pts["point"])))
    t["agent"] = np.where(t.get("qlearning_target", "") == "best_response", "best_response", t["agent"])
    label = t["mechanism"].astype(str)
    t["family"] = np.select([label.str.startswith("batch"), label.str.startswith("fcfs_first")],
                            ["batch", "lottery"], label)
    t["m"] = np.where(t["family"] == "lottery", label.str.replace("fcfs_first_", "").str.split("_").str[0], np.nan)
    t["m"] = pd.to_numeric(t["m"], errors="coerce")
    t["k"] = pd.to_numeric(np.where(t["family"] == "batch", label.str.replace("batch", ""), np.nan), errors="coerce")
    t["frozen_from"] = t.get("frozen_from", "").fillna("") if "frozen_from" in t else ""
    t["congested"] = (t["discard_risky"] > 0.5).astype(float)
    t["log_eps"] = np.log(t["eps"])
    return t


def main_rows(t, agent):
    """One row per (point, design): seed 1000, start accept, not frozen; with the gains over FCFS."""
    a = t[(t.agent == agent) & (t.train_seed == 1000) & (t.start == "accept") & (t.frozen_from == "")].copy()
    fcfs = a[a.family == "fcfs"].set_index("point")
    for y in ["welfare_all", "welfare_unhealthy", "welfare_healthy", "discard_risky"]:
        a[f"gain_{y}"] = a[y] - a["point"].map(fcfs[y])
    return a.dropna(subset=["gain_welfare_all"])


def features(rows, family):
    cols = CONTEXT + (["m"] if family == "lottery" else ["k"] if family == "batch" else [])
    return rows[cols].values.astype(float), cols


def fit(rows, family, target, classify=False):
    """Degree and lambda by 5-fold CV over the context points; returns the model and its CV scores."""
    X, _ = features(rows, family)
    y = rows[target].values.astype(float)
    folds = np.array_split(np.random.default_rng(0).permutation(len(y)), 5)
    model_class, loss = (Logistic, error_rate) if classify else (Ridge, lambda a, b: rmse(a, b))
    if classify and len(np.unique(y)) < 2:
        return None, {"cv": np.nan}
    (degree, lam), table = choose_by_cv(model_class, X, y, [1, 2, 3], [1e-4, 1e-3, 1e-2, 1e-1, 1.0], folds, loss)
    model = model_class(degree, lam).fit(X, y)
    pred = np.zeros(len(y))
    for val in folds:                                  # out-of-fold predictions for R2
        tr = np.setdiff1d(np.arange(len(y)), val)
        pred[val] = model_class(degree, lam).fit(X[tr], y[tr]).predict(X[val])
    score = {"degree": degree, "lambda": lam, "cv": min(r["val"] for r in table), "n": len(y)}
    if not classify:
        score["r2"] = r2(y, pred)
    else:
        score["majority_error"] = float(min(y.mean(), 1 - y.mean()))
    return model, score


def candidate_contexts(n=2000):
    rng = np.random.default_rng(7)
    box = {k: v for k, v in BOUNDS.items() if k in CONTEXT}
    return pd.DataFrame(latin_hypercube(n, box, rng))


def best_design(models, c_table, target):
    """For every context of c_table: predicted gain of each mechanism (lottery and batch at their best m
    or k on a grid) and the winner; the winner is 'clear' if it beats the runner-up by more than its
    cross-validation error."""
    pred, design, cv = {}, {}, {}
    for family, (model, score) in models.items():
        if model is None:
            continue
        cv[family] = score["cv"]
        if family in ("lottery", "batch"):
            grid = np.arange(0, 51, 5) if family == "lottery" else np.array([1, 2, 5, 10, 15, 20, 25, 30])
            values = []
            for g in grid:
                X = np.column_stack([c_table[CONTEXT].values, np.full(len(c_table), g)])
                if family == "lottery":       # m beyond the offer budget is FCFS
                    values.append(np.where(g < np.exp(c_table["log_eps"]) * LAMBDA_P, model.predict(X), 0.0))
                else:
                    values.append(model.predict(X))
            values = np.array(values)
            pred[family], design[family] = values.max(axis=0), grid[values.argmax(axis=0)]
        else:
            pred[family] = model.predict(c_table[CONTEXT].values)
    pred["fcfs"] = np.zeros(len(c_table))
    cv["fcfs"] = 0.0
    names = list(pred)
    P = np.column_stack([pred[n] for n in names])
    order = np.argsort(-P, axis=1)
    best = np.array(names)[order[:, 0]]
    margin = P[np.arange(len(P)), order[:, 0]] - P[np.arange(len(P)), order[:, 1]]
    clear = margin > np.array([cv[b] for b in best])
    out = c_table.copy()
    out["best"], out["margin"], out["clear"] = best, margin, clear
    for n in names:
        out[f"pred_{n}"] = pred[n]
    for f, d in design.items():
        out[f"best_{'m' if f == 'lottery' else 'k'}"] = d
    return out


def table_md(df, floatfmt=3):
    """A small markdown table."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report():
    t = load_cells()
    md = [f"# Surrogate and planner study\n\nWritten {time.strftime('%Y-%m-%d %H:%M')} from {len(t)} cells in "
          f"{OUT}. Design and definitions: docstring of experiments/planner.py. Congested = more than half the "
          "risky kidneys discarded (mean over the 5 evaluation worlds). Gains are over FCFS in the same context "
          "(same agent, training seed and evaluation worlds).\n"]
    if t.empty:
        (OUT / "REPORT.md").write_text("\n".join(md) + "\nNo cell yet.\n")
        return
    md.append("## Cells done\n")
    done = t.groupby(["agent", t.frozen_from.ne("").map({True: "frozen", False: "learned"})]).size()
    md.append(table_md(done.rename("cells").reset_index()) + "\n")

    for agent in ["best_response", "threshold", "bandit"]:
        rows = main_rows(t, agent)
        if rows.empty:
            continue
        md.append(f"## {agent}: outcomes per mechanism ({rows.point.nunique()} context points)\n")
        summary = rows.groupby("family").agg(points=("point", "nunique"), welfare_all=("welfare_all", "mean"),
                                             welfare_unhealthy=("welfare_unhealthy", "mean"),
                                             gain_all=("gain_welfare_all", "mean"),
                                             gain_unhealthy=("gain_welfare_unhealthy", "mean"),
                                             discard_risky=("discard_risky", "mean"), congested=("congested", "mean"),
                                             group_gain_unhealthy=("group_pooled_unhealthy", "mean"))
        md.append(table_md(summary.reset_index()) + "\n")
        # best mechanism per simulated point (exact, no surrogate)
        best = rows.loc[rows.groupby("point")["welfare_all"].idxmax(), ["point", "family"]]
        md.append("Best mechanism by simulated welfare (all patients), points won: "
                  + ", ".join(f"{f} {n}" for f, n in best.family.value_counts().items()) + ".\n")
        if agent != "best_response":
            br = main_rows(t, "best_response")
            br_best = br.loc[br.groupby("point")["welfare_all"].idxmax()].set_index("point")["family"]
            same = best.set_index("point")["family"].reindex(br_best.index).dropna()
            if len(same):
                agree = (same == br_best.reindex(same.index)).mean()
                md.append(f"Same best mechanism as best response on {agree:.0%} of {len(same)} common points.\n")
            continue
        # surrogates (best response)
        md.append("### Surrogates (best response)\n\nOne model per mechanism; inputs: context (unhealthy share, "
                  "risky share, s + r, log eps) plus m (lottery) or k (batch). CV over context points.\n")
        scores, models = [], {}
        for family, fam_rows in rows.groupby("family"):
            if family == "fcfs" or len(fam_rows) < MIN_ROWS:
                continue
            for target, classify in [("gain_welfare_all", False), ("gain_welfare_unhealthy", False),
                                     ("discard_risky", False), ("congested", True)]:
                model, score = fit(fam_rows, family, target, classify)
                scores.append({"mechanism": family, "target": target, **score})
                if target == "gain_welfare_all":
                    models[family] = (model, score)
        fcfs_rows = rows[rows.family == "fcfs"]
        if len(fcfs_rows) >= MIN_ROWS:
            for target, classify in [("welfare_all", False), ("discard_risky", False), ("congested", True)]:
                _, score = fit(fcfs_rows, "fcfs", target, classify)
                scores.append({"mechanism": "fcfs (level)", "target": target, **score})
        if scores:
            md.append(table_md(pd.DataFrame(scores)) + "\n")
            md.append("cv: validation RMSE (regression) or error rate (congested); r2: out-of-fold R2; "
                      "majority_error: error of always predicting the majority class.\n")
        noise = replication_noise(t)
        if noise is not None:
            md.append("### Simulation noise (replications)\n\nStandard deviation over training seeds 1000 / 3000 / "
                      "5000 at the replicated points (mean over points), to compare with the surrogates' CV error; "
                      "and how often start refuse ends in another regime than start accept.\n")
            md.append(table_md(noise) + "\n")
        if len(models) >= 3:
            c = candidate_contexts()
            b = best_design(models, c, "gain_welfare_all")
            b.to_csv(OUT / "report_best_design.csv", index=False)
            md.append("### Best mechanism per context (surrogate, 2000 contexts of the box)\n")
            share = b.groupby("best").agg(contexts=("clear", "size"), clear=("clear", "mean"),
                                          margin=("margin", "mean")).reset_index()
            md.append(table_md(share) + "\n")
            md.append("clear: share of those contexts where the margin over the runner-up exceeds the winner's "
                      "CV error (otherwise a tie within the surrogate's precision).\n")
            for var in ["unhealthy", "risky", "sr", "log_eps"]:
                bins = pd.cut(b[var], 4)
                tab = pd.crosstab(bins, b["best"], normalize="index").round(2)
                md.append(f"Winner share by {var}:\n\n" + table_md(tab.reset_index().astype({var: str}), 2) + "\n")
            if "best_m" in b:
                md.append(f"Best lottery m (where the lottery is predicted best overall or not): median "
                          f"{b.best_m.median():g}, quartiles {b.best_m.quantile(.25):g}-{b.best_m.quantile(.75):g}.\n")
            if "best_k" in b:
                md.append(f"Best batch k: median {b.best_k.median():g}, quartiles "
                          f"{b.best_k.quantile(.25):g}-{b.best_k.quantile(.75):g}.\n")
            md.append(verification(t, models))
        md.append(naive_vs_adaptive(t))
    (OUT / "REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


def replication_noise(t):
    a = t[(t.agent == "best_response") & (t.frozen_from == "")]
    reps = a[a.train_seed.isin([1000, 3000, 5000]) & (a.start == "accept")]
    counts = reps.groupby(["point", "mechanism"]).train_seed.nunique()
    full = counts[counts == 3].index
    if len(full) == 0:
        return None
    r = reps.set_index(["point", "mechanism"]).loc[full].reset_index()
    sd = r.groupby(["point", "family"])[["welfare_all", "welfare_unhealthy", "discard_risky"]].std().groupby("family").mean()
    refuse = a[a.start == "refuse"].set_index(["point", "mechanism"])["congested"]
    accept = reps[reps.train_seed == 1000].set_index(["point", "mechanism"])["congested"]
    common = refuse.index.intersection(accept.index)
    out = sd.reset_index()
    if len(common):
        flips = (refuse.loc[common] != accept.loc[common]).groupby(level=1).mean()
        fam = pd.Series({m: (("batch" if m.startswith("batch") else "lottery" if m.startswith("fcfs_first") else m))
                         for m in flips.index})
        out["start_changes_regime"] = out["family"].map(flips.groupby(fam).mean())
    return out


def naive_vs_adaptive(t):
    """The naive planner keeps the strategies learned under FCFS (or under the lottery m = 10 / batch k = 10)
    and picks the design that looks best with them; the adaptive planner lets patients re-learn."""
    a = t[t.agent == "best_response"]
    frozen = a[a.frozen_from != ""]
    learned = a[(a.frozen_from == "") & (a.train_seed == 1000) & (a.start == "accept")]
    if frozen.empty:
        return ""
    md = ["### Naive planner vs adaptive planner (best response)\n"]
    rows = []
    for source in sorted(frozen.frozen_from.unique()):
        f = frozen[frozen.frozen_from == source]
        for point, fp in f.groupby("point"):
            own = learned[(learned.point == point) & (learned.mechanism == source)]
            options = pd.concat([fp, own])                  # the designs the naive planner compares
            ad = learned[(learned.point == point) & learned.mechanism.isin(options.mechanism)]
            if len(ad) < len(options.mechanism.unique()):
                continue                                     # adaptive cells not all done yet
            naive_choice = options.loc[options.welfare_all.idxmax(), "mechanism"]
            adaptive = ad.set_index("mechanism")["welfare_all"]
            rows.append({"frozen_from": source, "point": point, "naive_choice": naive_choice,
                         "adaptive_choice": adaptive.idxmax(),
                         "naive_predicted": options.welfare_all.max(),
                         "naive_realized": adaptive[naive_choice], "adaptive_best": adaptive.max()})
    if not rows:
        return "\n".join(md) + "\nAdaptive cells not done yet.\n"
    r = pd.DataFrame(rows)
    r["loss"] = r.adaptive_best - r.naive_realized
    r["overestimate"] = r.naive_predicted - r.naive_realized
    r.to_csv(OUT / "report_naive.csv", index=False)
    s = r.groupby("frozen_from").agg(points=("point", "size"),
                                     same_choice=("naive_choice", lambda x: float((x == r.loc[x.index, "adaptive_choice"]).mean())),
                                     mean_loss=("loss", "mean"), max_loss=("loss", "max"),
                                     mean_overestimate=("overestimate", "mean")).reset_index()
    md.append(table_md(s) + "\n")
    md.append("same_choice: share of points where both planners pick the same design; loss: welfare (all patients, "
              "after re-learning) given up by the naive choice; overestimate: welfare the naive planner expects "
              "minus what it gets once patients re-learn.\n")
    choices = r.groupby(["frozen_from", "naive_choice"]).size().rename("points").reset_index()
    md.append("Naive choices:\n\n" + table_md(choices) + "\n")
    return "\n".join(md)


def verification_contexts():
    rng = np.random.default_rng(99)
    box = {k: v for k, v in BOUNDS.items() if k in CONTEXT}
    c = pd.DataFrame(latin_hypercube(5, box, rng))
    c["eps"] = np.exp(c["log_eps"]).round(3)
    for col in ["unhealthy", "risky", "sr"]:
        c[col] = c[col].round(3)
    c["log_eps"] = np.log(c["eps"])
    return c


def verify_jobs():
    t = load_cells()
    rows = main_rows(t, "best_response")
    models = {f: fit(r, f, "gain_welfare_all")[:2] for f, r in rows.groupby("family")
              if f != "fcfs" and len(r) >= MIN_ROWS}
    c = verification_contexts()
    b = best_design(models, c, "gain_welfare_all")
    b.to_csv(OUT / "verify_predictions.csv", index=False)
    jobs = []
    for r in b.itertuples():
        point = pd.Series({"eps": r.eps, "sr": r.sr, "risky": r.risky, "unhealthy": r.unhealthy})
        m = int(r.best_m) if r.best == "lottery" else None
        k = int(r.best_k) if r.best == "batch" else None
        best_args = mechanism_args(r.best, m=m, k=k)[0] if r.best != "fcfs" else "--mechanism fcfs"
        for a in dict.fromkeys([best_args, "--mechanism fcfs"]):
            jobs += [job(point, "best_response", a, f"--train-seed {s}") for s in (1000, 3000, 5000)]
    (OUT / "jobs_5_verify.txt").write_text("\n".join(jobs) + "\n")
    print(b[["unhealthy", "risky", "sr", "eps", "best", "margin", "clear"]].to_string())
    print(f"jobs_5_verify.txt: {len(jobs)} cells")


def verification(t, models):
    path = OUT / "verify_predictions.csv"
    if not path.exists():
        return ""
    pred = pd.read_csv(path)
    a = t[(t.agent == "best_response") & (t.frozen_from == "") & (t.start == "accept")]
    md = ["### Verification at 5 new contexts (3 training seeds)\n"]
    rows = []
    for r in pred.itertuples():
        here = a[np.isclose(a.eps, r.eps) & np.isclose(a.sr, r.sr) & np.isclose(a.risky, r.risky)
                 & np.isclose(a.unhealthy, r.unhealthy)]
        fcfs = here[here.family == "fcfs"].set_index("train_seed")["welfare_all"]
        best = here[here.family == r.best]
        if r.best == "lottery":
            best = best[best.m == r.best_m]
        if r.best == "batch":
            best = best[best.k == r.best_k]
        gain = (best.set_index("train_seed")["welfare_all"] - fcfs).dropna()
        if r.best == "fcfs" or len(gain) == 0:
            continue
        half = 4.303 * gain.std(ddof=1) / np.sqrt(len(gain)) if len(gain) > 1 else np.nan
        rows.append({"unhealthy": r.unhealthy, "risky": r.risky, "sr": r.sr, "eps": r.eps, "best": r.best,
                     "predicted_gain": getattr(r, f"pred_{r.best}"), "simulated_gain": gain.mean(),
                     "ci95": half, "seeds": len(gain)})
    if not rows:
        return "\n".join(md) + "\nVerification cells not done yet.\n"
    return "\n".join(md) + "\n" + table_md(pd.DataFrame(rows)) + "\n"


if args.jobs:
    make_jobs()
elif args.verify_jobs:
    verify_jobs()
elif args.report:
    report()
