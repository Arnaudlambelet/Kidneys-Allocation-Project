"""Every table and figure of the report, from the cells of the report run (tag report-v1) only.

    python experiments/report_stats.py --commit 39486aa      # results/report/: tables (.csv, .tex), figures, REPORT.md

Each cell's .txt header must name the report-v1 commit and say "uncommitted changes: no"; a cell made by
any other version is refused (counted and listed in REPORT.md, never used). Blocks (cluster/make_report_jobs.py):
  C  convergence (results/report_C/rounds/)       B  level 0, AJQ Example 1 (results/report_B)
  A  core grid (results/report_A)                 D  market maps (results/report_D)
  F  robustness (results/report_F)                planner (results/planner)
Statistics:
  - per mechanism x agent x eps x start: mean and 95% CI over training seeds (Student t) of the welfare of
    each type and of all patients and of the risky discards; share of seeds congested (risky discarded
    > 50%); share of seeds where the small group of a type on the pooled best response gains significantly
    (mean - ci95 > 0 for at least one type);
  - paired Wilcoxon signed-rank test of welfare (all) against FCFS: same agent, eps, start and training seed,
    hence the same evaluation worlds;
  - agent dependence per mechanism: max - min over the 5 agents of mean welfare (all), Kruskal-Wallis
    test over the agents' seed values;
  - level 0: the AJQ profile each agent reaches from each start, waits and welfare next to AJQ;
  - convergence: welfare, discards, mean |dV| per round; change after round 30;
  - market maps: best mechanism per market for each agent; agreement between agents;
  - waits of each type by kidney type, CIT, and welfare against them (Spearman over cells);
  - robustness: change vs the base case (block A, eps 0.1, start accept, the same seeds);
  - planner: winners per point, naive vs adaptive, surrogates with CV grouped by context point, capacity
    (s + r) vs excess discards, constrained lottery optimum.
"""
import argparse
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from kidneysim.surrogate import Ridge, choose_by_cv, rmse, r2

parser = argparse.ArgumentParser()
parser.add_argument("--commit", required=True, help="short hash of report-v1 (git rev-parse --short report-v1)")
parser.add_argument("--results", default="results", help="folder holding the report run's results")
args = parser.parse_args()
RESULTS = Path(args.results)
OUT = RESULTS / "report"
OUT.mkdir(parents=True, exist_ok=True)
AGENTS = ["threshold", "bandit", "value_network", "qlambda", "best_response"]
MECHANISMS = ["fcfs", "batch10", "oracle", "predictor", "pi", "fcfs_random_0", "fcfs_first_10"]
TYPES = ["healthy", "unhealthy"]
REFUSED = []          # (file, reason)
MD = ["# Report statistics", ""]


# ---------------------------------------------------------------- loading

def header(txt):
    """The 4 header lines of a result file: command, date, commit, uncommitted changes."""
    with open(txt) as f:
        lines = [next(f, "") for _ in range(4)]
    return dict(line.strip().split(": ", 1) for line in lines if ": " in line)


def load(folder):
    """Every cell CSV of a folder made by report-v1 with a clean tree; other versions are refused."""
    rows = []
    for csv in sorted(glob.glob(str(RESULTS / folder / "*.csv"))):
        if Path(csv).stem.startswith(("contexts", "report", "jobs")):
            continue                     # study files, not cells
        txt = Path(csv).with_suffix(".txt")
        if not txt.exists():
            REFUSED.append((csv, "no .txt header"))
            continue
        h = header(txt)
        if h.get("commit") != args.commit or h.get("uncommitted changes") != "no":
            REFUSED.append((csv, f"commit {h.get('commit')}, uncommitted {h.get('uncommitted changes')}"))
            continue
        rows.append(pd.read_csv(csv))
    if not rows:
        return pd.DataFrame()
    t = pd.concat(rows, ignore_index=True)
    # agent label: qlearning is our Q(lambda) unless its target is Arnaud's best response
    target = t["qlearning_target"] if "qlearning_target" in t else ""
    t["agent"] = np.where((t["agent"] == "qlearning") & (target == "best_response"), "best_response",
                          np.where(t["agent"] == "qlearning", "qlambda", t["agent"]))
    t["congested"] = (t["discard_risky"] > 0.5).astype(float)
    sig = [(t[f"group_pooled_{x}"] - t[f"group_pooled_{x}_ci95"] > 0) for x in TYPES if f"group_pooled_{x}" in t]
    t["small_group_gains"] = np.logical_or.reduce(sig).astype(float) if sig else np.nan
    return t


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def md_table(df):
    """A DataFrame as a markdown table (numbers to 3 decimals)."""
    cell = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def save(df, name, caption):
    """A table as .csv and .tex in results/report/, and in REPORT.md."""
    if df.empty:
        MD.extend([f"### {caption}", "", "(no rows yet)", ""])
        return
    df.to_csv(OUT / f"{name}.csv", index=False)
    df.to_latex(OUT / f"{name}.tex", index=False, float_format="%.3f", caption=caption, label=f"tab:{name}")
    MD.extend([f"### {caption}", "", md_table(df), ""])


# ---------------------------------------------------------------- block A

def summary_table(t, keys):
    """Mean and 95% CI over seeds of the main outcomes, share congested and share with a small-group gain."""
    out = []
    for key, g in t.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["seeds"] = len(g)
        for y in ["welfare_healthy", "welfare_unhealthy", "welfare_all", "discard_risky"]:
            row[y], row[f"{y}_ci95"] = g[y].mean(), ci95(g[y])
        row["congested"] = g["congested"].mean()
        row["small_group_gains"] = g["small_group_gains"].mean()
        out.append(row)
    return pd.DataFrame(out)


def wilcoxon_vs_fcfs(t):
    """Paired over training seeds (same evaluation worlds): welfare (all) of each mechanism minus FCFS."""
    out = []
    keys = ["agent", "eps", "start", "train_seed"]
    fcfs = t[t.mechanism == "fcfs"].set_index(keys)["welfare_all"]
    for (agent, eps, start, mech), g in t[t.mechanism != "fcfs"].groupby(["agent", "eps", "start", "mechanism"]):
        diff = (g.set_index(keys)["welfare_all"] - fcfs).dropna()
        p = stats.wilcoxon(diff).pvalue if len(diff) > 0 and (diff != 0).any() else 1.0
        out.append({"agent": agent, "eps": eps, "start": start, "mechanism": mech, "seeds": len(diff),
                    "gain": diff.mean(), "gain_ci95": ci95(diff), "wilcoxon_p": p})
    return pd.DataFrame(out)


def agent_dependence(t):
    """Per mechanism, eps and start: spread of mean welfare over the agents, Kruskal-Wallis over seeds."""
    out = []
    for (mech, eps, start), g in t.groupby(["mechanism", "eps", "start"]):
        groups = [x["welfare_all"].values for _, x in g.groupby("agent")]
        means = g.groupby("agent")["welfare_all"].mean()
        varies = len(groups) > 1 and len(np.unique(np.concatenate(groups))) > 1
        out.append({"mechanism": mech, "eps": eps, "start": start, "agents": len(groups),
                    "best_agent": means.idxmax(), "worst_agent": means.idxmin(),
                    "spread": means.max() - means.min(),
                    "kruskal_p": stats.kruskal(*groups).pvalue if varies else 1.0})
    return pd.DataFrame(out).sort_values(["eps", "start", "spread"])


def figure_core(s):
    """Welfare (all) per mechanism, one marker per agent, CI bars; one panel per eps x start."""
    panels = s[["eps", "start"]].drop_duplicates().values
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), sharey=True, squeeze=False)
    for ax, (eps, start) in zip(axes[0], panels):
        p = s[(s.eps == eps) & (s.start == start)]
        for i, agent in enumerate(AGENTS):
            a = p[p.agent == agent].set_index("mechanism").reindex(MECHANISMS)
            x = np.arange(len(MECHANISMS)) + (i - 2) * 0.12
            ax.errorbar(x, a["welfare_all"], yerr=a["welfare_all_ci95"], fmt="o", ms=4, label=agent)
        ax.set_xticks(range(len(MECHANISMS)))
        ax.set_xticklabels(MECHANISMS, rotation=45, ha="right")
        ax.set_title(f"eps {eps:g}, start {start}")
    axes[0][0].set_ylabel("welfare, all patients")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "core_welfare.png", dpi=150)
    plt.close(fig)


WAIT_CIT = ["wait_healthy_safe", "wait_healthy_risky", "wait_unhealthy_safe", "wait_unhealthy_risky",
            "share_transplanted_healthy", "share_transplanted_unhealthy", "cit_transplanted_mean",
            "cit_transplanted_q90", "kappa_risky"]


def waits_and_cit(t):
    """Waits of each type by kidney type, share transplanted, CIT and quality of the transplanted kidneys:
    mean over seeds per mechanism x agent x eps x start; and how welfare moves with them across cells
    (Spearman correlation over every cell)."""
    keys = ["mechanism", "agent", "eps", "start"]
    table = t.groupby(keys)[["welfare_healthy", "welfare_unhealthy"] + WAIT_CIT].mean().reset_index()
    save(table, "waits_cit", "Waits (years) by type and kidney type, share transplanted, CIT (hours) and "
         "quality of transplanted risky kidneys")
    links = []
    for welfare in ["welfare_healthy", "welfare_unhealthy", "welfare_all"]:
        for x in ["wait_healthy_safe", "wait_unhealthy_safe", "wait_unhealthy_risky", "cit_transplanted_mean"]:
            ok = t[[welfare, x]].dropna()
            rho, p = stats.spearmanr(ok[welfare], ok[x]) if len(ok) > 2 else (np.nan, np.nan)
            links.append({"welfare": welfare, "measure": x, "cells": len(ok), "spearman": rho, "p": p})
    save(pd.DataFrame(links), "welfare_links", "Welfare against waits and CIT across cells (Spearman)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    pairs = [("wait_healthy_safe", "welfare_healthy"), ("wait_unhealthy_safe", "welfare_unhealthy"),
             ("cit_transplanted_mean", "welfare_all")]
    for ax, (x, y) in zip(axes, pairs):
        for mech in MECHANISMS:
            g = t[t.mechanism == mech]
            ax.scatter(g[x], g[y], s=8, label=mech)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "welfare_vs_wait_cit.png", dpi=150)
    plt.close(fig)


def block_a():
    t = load("report_A")
    if t.empty:
        MD.append("Block A: no cells yet.\n")
        return t
    MD.extend(["## Block A: every agent under every mechanism", ""])
    s = summary_table(t, ["mechanism", "agent", "eps", "start"])
    save(s, "core_summary", "Core grid: mean and 95% CI over training seeds")
    save(wilcoxon_vs_fcfs(t), "core_wilcoxon", "Welfare gain over FCFS, paired over seeds (Wilcoxon)")
    save(agent_dependence(t), "agent_dependence", "Agent dependence: spread of welfare over the 5 agents")
    figure_core(s)
    waits_and_cit(t)
    return t


# ---------------------------------------------------------------- block B

def block_b():
    t = load("report_B")
    if t.empty:
        MD.append("Block B: no cells yet.\n")
        return
    MD.extend(["## Block B: level 0 (AJQ Example 1)", ""])
    profiles = t.groupby(["agent", "start", "ajq_profile"]).size().unstack(fill_value=0).reset_index()
    save(profiles, "level0_profiles", "Level 0: AJQ profile reached (number of seeds)")
    keys = ["wait_safe", "wait_risky", "discard_risky", "welfare_healthy", "welfare_unhealthy"]
    out = []
    for (agent, start, profile), g in t.groupby(["agent", "start", "ajq_profile"]):
        row = {"agent": agent, "start": start, "profile": profile, "seeds": len(g)}
        for k in keys:
            row[k] = g[k].mean()
            row[f"ajq_{k}"] = g[f"ajq_eq1_{k}" if profile == "eq1" else f"ajq_eq2_{k}"].iloc[0] \
                if profile in ("eq1", "eq2") else np.nan
        for x in TYPES:
            row[f"risky_offers_accepted_{x}"] = g[f"risky_offers_accepted_{x}"].mean()
            row[f"small_group_{x}"] = g[f"group_pooled_{x}"].mean()
        out.append(row)
    save(pd.DataFrame(out), "level0_vs_ajq", "Level 0: simulated outcomes next to AJQ's fluid limit")


# ---------------------------------------------------------------- block C

def block_c():
    files = sorted(glob.glob(str(RESULTS / "report_C" / "rounds" / "*.csv")))
    rows = []
    for csv in files:
        h = header(Path(csv).with_suffix(".txt"))
        if h.get("commit") != args.commit or h.get("uncommitted changes") != "no":
            REFUSED.append((csv, f"commit {h.get('commit')}"))
            continue
        r = pd.read_csv(csv)
        r["cell"] = Path(csv).stem
        rows.append(r)
    if not rows:
        MD.append("Block C: no cells yet.\n")
        return
    MD.extend(["## Block C: convergence over 100 rounds", ""])
    cells = load("report_C")[["cell", "agent", "mechanism", "train_seed"]]
    r = pd.concat(rows, ignore_index=True).merge(cells, on="cell")
    out = []
    for (agent, mech, seed), g in r.groupby(["agent", "mechanism", "train_seed"]):
        at30, after = g[g["round"] == 30], g[g["round"] > 30]
        frontier = [c for c in g if c.startswith("frontier_risky_")]
        g = g.sort_values("round")
        moved = g[frontier].diff().abs().sum(axis=1) > 0          # the rule changed in this round
        changes = int(moved[g["round"] > 30].sum())
        out.append({"agent": agent, "mechanism": mech, "seed": seed,
                    "welfare_all_30": at30["welfare_all"].mean(), "welfare_all_31_100": after["welfare_all"].mean(),
                    "discard_risky_30": at30["discard_risky"].mean(), "discard_risky_31_100": after["discard_risky"].mean(),
                    "rounds_frontier_changes_after_30": changes,
                    "mean_abs_dV_31_100": after[[c for c in g if c.startswith("mean_abs_dV")]].mean().mean()})
    save(pd.DataFrame(out), "convergence", "Convergence: round 30 vs rounds 31-100 (training worlds)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, mech in zip(axes, ["fcfs", "pi", "fcfs_first_10"]):
        for (agent, seed), g in r[r.mechanism == mech].groupby(["agent", "train_seed"]):
            ax.plot(g["round"], g["welfare_all"], label=f"{agent} {seed}", lw=1)
        ax.axvline(30, color="grey", ls=":")
        ax.set_title(mech)
        ax.set_xlabel("training round")
    axes[0].set_ylabel("welfare, all (training worlds)")
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- block D

def block_d():
    t = load("report_D")
    if t.empty:
        MD.append("Block D: no cells yet.\n")
        return
    MD.extend(["## Block D: market maps", ""])
    m = t.groupby(["agent", "risky_share", "unhealthy_share", "mechanism"])["welfare_all"].mean().reset_index()
    best = m.loc[m.groupby(["agent", "risky_share", "unhealthy_share"])["welfare_all"].idxmax()]
    wide = best.pivot_table(index=["risky_share", "unhealthy_share"], columns="agent", values="mechanism",
                            aggfunc="first").reset_index()
    agents = [a for a in AGENTS if a in wide]
    wide["agents_agree"] = wide[agents].nunique(axis=1) == 1
    save(wide, "market_best_mechanism", "Market maps: best mechanism (welfare, all) per market and agent")
    MD.append(f"The best mechanism is the same for every agent in {wide.agents_agree.mean():.0%} of the markets.\n")
    fig, axes = plt.subplots(1, len(agents), figsize=(3.6 * len(agents), 3.4), squeeze=False)
    codes = {name: i for i, name in enumerate(MECHANISMS)}
    for ax, agent in zip(axes[0], agents):
        grid = wide.pivot(index="unhealthy_share", columns="risky_share", values=agent)
        ax.imshow(grid.apply(lambda col: col.map(codes)).values.astype(float), origin="lower", cmap="tab10", vmin=0, vmax=9)
        for i, u in enumerate(grid.index):
            for j, r in enumerate(grid.columns):
                ax.text(j, i, str(grid.iloc[i, j])[:6], ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(grid.columns)))
        ax.set_xticklabels(grid.columns)
        ax.set_yticks(range(len(grid.index)))
        ax.set_yticklabels(grid.index)
        ax.set_xlabel("risky share")
        ax.set_title(agent)
    axes[0][0].set_ylabel("unhealthy share")
    fig.tight_layout()
    fig.savefig(OUT / "market_maps.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- block F

def block_f(core):
    t = load("report_F")
    if t.empty or core.empty:
        MD.append("Block F: no cells yet.\n")
        return
    MD.extend(["## Block F: robustness", ""])
    t["scenario"] = np.select([t.get("decision_noise", 0) > 0, t.get("kidney_rate_sd", 0) > 0],
                              ["decision noise 0.1", "supply sd 0.2"], "blood groups")
    base = core[(core.eps == 0.1) & (core.start == "accept")].set_index(["agent", "mechanism", "train_seed"])
    out = []
    for (scenario, agent, mech), g in t.groupby(["scenario", "agent", "mechanism"]):
        b = base.reindex(pd.MultiIndex.from_frame(g[["agent", "mechanism", "train_seed"]]))
        d = g["welfare_all"].values - b["welfare_all"].values
        out.append({"scenario": scenario, "agent": agent, "mechanism": mech, "seeds": len(g),
                    "welfare_all": g["welfare_all"].mean(), "change": np.nanmean(d), "change_ci95": ci95(d),
                    "discard_risky": g["discard_risky"].mean(),
                    "discard_change": np.nanmean(g["discard_risky"].values - b["discard_risky"].values)})
    save(pd.DataFrame(out), "robustness", "Robustness: change vs the base case (eps 0.1, start accept, same seeds)")


# ---------------------------------------------------------------- planner

def grouped_fit(X, y, points):
    """Ridge with degree and lambda chosen by 5-fold CV where a fold holds whole context points."""
    unique = np.random.default_rng(0).permutation(np.unique(points))
    folds = [np.flatnonzero(np.isin(points, part)) for part in np.array_split(unique, 5)]
    (degree, lam), table = choose_by_cv(Ridge, X, y, [1, 2, 3], [1e-4, 1e-3, 1e-2, 1e-1, 1.0], folds,
                                        lambda a, b: rmse(a, b))
    pred = np.zeros(len(y))
    for val in folds:
        train = np.setdiff1d(np.arange(len(y)), val)
        pred[val] = Ridge(degree, lam).fit(X[train], y[train]).predict(X[val])
    return {"degree": degree, "lambda": lam, "cv_rmse": min(r["val"] for r in table), "r2": r2(y, pred), "n": len(y)}


def planner():
    t = load("planner")
    if t.empty:
        MD.append("Planner: no cells yet.\n")
        return
    MD.extend(["## Planner and surrogate", ""])
    pts = pd.read_csv(RESULTS / "planner" / "contexts.csv")
    key = lambda d: d[["unhealthy", "risky", "sr", "eps"]].round(3).astype(str).agg("|".join, axis=1)
    t = t.rename(columns={"unhealthy_share": "unhealthy", "risky_share": "risky"})
    t["point"] = key(t).map(dict(zip(key(pts), pts["point"])))
    label = t["mechanism"].astype(str)
    t["family"] = np.select([label.str.startswith("batch"), label.str.startswith("fcfs_first")], ["batch", "lottery"], label)
    t["m"] = pd.to_numeric(np.where(t.family == "lottery", label.str.replace("fcfs_first_", ""), np.nan), errors="coerce")
    t["k"] = pd.to_numeric(np.where(t.family == "batch", label.str.replace("batch", ""), np.nan), errors="coerce")
    t["frozen_from"] = t["frozen_from"].fillna("") if "frozen_from" in t else ""
    t = t[t.point.notna()]                                  # verification contexts are not grid points
    main =t[(t.train_seed == 1000) & (t.start == "accept") & (t.frozen_from == "")].copy()
    fcfs = main[main.family == "fcfs"].set_index(["agent", "point"])
    for y in ["welfare_all", "welfare_unhealthy", "discard_risky"]:
        main[f"gain_{y}"] = main[y].values - fcfs[y].reindex(pd.MultiIndex.from_frame(main[["agent", "point"]])).values
    # winners per point, by simulated welfare
    winners = main.loc[main.groupby(["agent", "point"])["welfare_all"].idxmax()]
    save(winners.groupby(["agent", "family"]).size().rename("points").reset_index(),
         "planner_winners", "Planner: best mechanism family per context point (simulated welfare, all)")
    # surrogates with CV grouped by context point
    scores = []
    context = ["unhealthy", "risky", "sr", "eps"]
    for (agent, family), g in main[main.family != "fcfs"].dropna(subset=["gain_welfare_all"]).groupby(["agent", "family"]):
        cols = context + (["m"] if family == "lottery" else ["k"] if family == "batch" else [])
        X = g[cols].astype(float).values
        X[:, 3] = np.log(X[:, 3])
        if len(np.unique(g.point)) >= 10:
            for target in ["gain_welfare_all", "gain_welfare_unhealthy"]:
                scores.append({"agent": agent, "family": family, "target": target,
                               **grouped_fit(X, g[target].values, g.point.values)})
    save(pd.DataFrame(scores), "planner_surrogates", "Surrogates of the gain over FCFS, CV grouped by context point")
    # capacity vs excess discards: risky discards of FCFS minus the lowest of any design at the same point
    lowest = main.groupby(["agent", "point"])["discard_risky"].min()
    f = main[main.family == "fcfs"].copy()
    f["excess_discards"] = f["discard_risky"].values - lowest.reindex(pd.MultiIndex.from_frame(f[["agent", "point"]])).values
    bins = pd.cut(f["sr"], [0.4, 0.6, 0.8, 1.0, 1.2], include_lowest=True)
    save(f.groupby(["agent", bins], observed=True)["excess_discards"].mean().unstack().reset_index(),
         "capacity_excess_discards", "FCFS excess risky discards (vs the best design at the point) by capacity s + r")
    # constrained lottery optimum on the points with every m (0, 10, 25, 50): largest m with excess discards
    # <= 5% (over the lowest of these m) and unhealthy welfare within 0.01 of the best of these m
    lot = main[(main.family == "lottery") & main.m.isin([0, 10, 25, 50])]
    out = []
    for (agent, point), g in lot.groupby(["agent", "point"]):
        if g.m.nunique() < 4:
            continue
        ok = g[(g.discard_risky - g.discard_risky.min() <= 0.05) &
               (g.welfare_unhealthy >= g.welfare_unhealthy.max() - 0.01)]
        out.append({"agent": agent, "point": point, "m_star": ok.m.max() if len(ok) else np.nan})
    if out:
        o = pd.DataFrame(out)
        save(o.groupby(["agent", "m_star"]).size().rename("points").reset_index(),
             "lottery_constrained_optimum", "Constrained lottery optimum: largest m (excess discards <= 5%, "
             "unhealthy welfare within 0.01 of the best)")
    # naive vs adaptive, per agent: the naive planner keeps the rules learned at the lottery m = 10 (batch k = 10;
    # for best response also under FCFS) and picks the design that looks best with them; the adaptive planner
    # lets patients re-learn at every design. Per point: same choice?, welfare (all) lost by the naive choice
    # once patients re-learn, and what the naive planner expected minus what it gets
    frozen = t[t.frozen_from != ""]
    learned = t[(t.frozen_from == "") & (t.train_seed == 1000) & (t.start == "accept")]
    rows = []
    for (agent, source, point), fp in frozen.groupby(["agent", "frozen_from", "point"]):
        mine = learned[(learned.agent == agent) & (learned.point == point)]
        options = pd.concat([fp, mine[mine.mechanism == source]])
        adaptive = mine[mine.mechanism.isin(options.mechanism)].drop_duplicates("mechanism").set_index("mechanism")
        if len(adaptive) < options.mechanism.nunique():
            continue                                        # adaptive cells not all there
        choice = options.loc[options.welfare_all.idxmax(), "mechanism"]
        rows.append({"agent": agent, "frozen_from": source, "point": point,
                     "same_choice": choice == adaptive.welfare_all.idxmax(),
                     "loss": adaptive.welfare_all.max() - adaptive.welfare_all[choice],
                     "overestimate": options.welfare_all.max() - adaptive.welfare_all[choice]})
    if rows:
        r = pd.DataFrame(rows)
        r.to_csv(OUT / "naive_vs_adaptive_points.csv", index=False)
        save(r.groupby(["agent", "frozen_from"]).agg(points=("point", "size"), same_choice=("same_choice", "mean"),
                                                     mean_loss=("loss", "mean"), worst_loss=("loss", "max"),
                                                     naive_minus_actual=("overestimate", "mean")).reset_index(),
             "naive_vs_adaptive", "Naive vs adaptive planner per agent: same choice (share of points), welfare "
             "lost by the naive choice (mean, worst), naive expected minus actual")

core = block_a()
block_b()
block_c()
block_d()
block_f(core)
planner()
MD.extend(["## Refused cells", "", f"{len(REFUSED)} cell files not made by commit {args.commit} with a clean tree "
           "(not used)." + ("" if not REFUSED else " First ones:"), ""]
          + [f"- {f}: {why}" for f, why in REFUSED[:20]])
(OUT / "REPORT.md").write_text("\n".join(MD) + "\n")
print(f"{OUT}/: {len(list(OUT.glob('*.csv')))} tables, {len(list(OUT.glob('*.png')))} figures; "
      f"{len(REFUSED)} cells refused")
