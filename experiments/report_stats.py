"""Every table and figure of the report, from the saved cells of the accepted code versions only.
    python experiments/report_stats.py --commit <hash> [<hash> ...] --results results"""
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
parser.add_argument("--commit", nargs="+", required=True,
                    help="short hashes of the code versions accepted (git rev-parse --short <tag>)")
parser.add_argument("--results", default="results", help="folder holding the report run's results")
args = parser.parse_args()
RESULTS = Path(args.results)
OUT = RESULTS / "report"
OUT.mkdir(parents=True, exist_ok=True)
AGENTS = ["tabular_q", "value_network", "bandit", "best_response_q"]
MECHANISMS = ["fcfs", "batch10", "oracle", "predictor", "pi", "random_order", "lottery_10"]
NAMES = {"tabular_q": "Tabular Q", "value_network": "Value network", "bandit": "Bandit",
         "best_response_q": "Best-response Q", "fcfs": "FCFS", "batch10": "Batch 10", "oracle": "Oracle",
         "predictor": "ML predictor", "pi": "AJQ's Pi", "random_order": "Random order", "lottery_10": "Lottery (m = 10)"}
TYPES = ["healthy", "unhealthy"]
REFUSED = []          # (file, reason)
MD = ["# Report statistics", ""]


# ---------------------------------------------------------------- loading

def header(txt):
    """The 4 header lines of a result file: command, date, commit, uncommitted changes."""
    with open(txt, encoding="utf-8") as f:
        lines = [next(f, "") for _ in range(4)]
    return dict(line.strip().split(": ", 1) for line in lines if ": " in line)


def load(folder):
    """Every cell CSV of a folder made by report-v1 with a clean tree; other versions are refused."""
    rows = []
    for csv in sorted(glob.glob(str(RESULTS / folder / "*.csv"))):
        if Path(csv).stem.startswith(("contexts", "report", "jobs", "verify")):
            continue                     # study files, not cells
        txt = Path(csv).with_suffix(".txt")
        if not txt.exists():
            REFUSED.append((csv, "no .txt header"))
            continue
        h = header(txt)
        if h.get("commit") not in args.commit or h.get("uncommitted changes") != "no":
            REFUSED.append((csv, f"commit {h.get('commit')}, uncommitted {h.get('uncommitted changes')}"))
            continue
        rows.append(pd.read_csv(csv))
    if not rows:
        return pd.DataFrame()
    t = pd.concat(rows, ignore_index=True)
    # names of report-v1 cells: agent qlearning (+ target), fcfs_first_<m>, fcfs_random_0; the threshold learner
    # of report-v1 gives exactly tabular Q's numbers, so it is left out
    target = t["qlearning_target"] if "qlearning_target" in t else pd.Series("", index=t.index)
    t["agent"] = np.where(t["agent"] == "qlearning",
                          np.where(target == "best_response", "best_response_q", "tabular_q"), t["agent"])
    t = t[t["agent"] != "threshold"].copy()
    for column in ("mechanism", "frozen_from"):
        if column in t:
            t[column] = (t[column].fillna("").astype(str).str.replace(r"^fcfs_first_", "lottery_", regex=True)
                         .replace({"fcfs_random_0": "random_order"}))
    t["frozen_mechanism"] = t["cell"].astype(str).str.contains("_mechanism_from_")    # block H cells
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
            x = np.arange(len(MECHANISMS)) + (i - 1.5) * 0.15
            ax.errorbar(x, a["welfare_all"], yerr=a["welfare_all_ci95"], fmt="o", ms=4, label=NAMES[agent])
        ax.set_xticks(range(len(MECHANISMS)))
        ax.set_xticklabels([NAMES[m] for m in MECHANISMS], rotation=45, ha="right")
        ax.set_title(f"eps {eps:g}, start {start}")
    axes[0][0].set_ylabel("welfare, all patients")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "core_welfare.png", dpi=150)
    plt.close(fig)


WAIT_CIT = ["wait_healthy_safe", "wait_healthy_risky", "wait_unhealthy_safe", "wait_unhealthy_risky",
            "share_transplanted_healthy", "share_transplanted_unhealthy", "cit_safe_mean", "cit_risky_mean", "cit_transplanted_mean",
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


def bellman_benchmark(t):
    """Distance of each learner to Bellman's best reply: gain of a 3% group switching to it (mean, seeds where
    it is significant), gain of the whole type, agreement with it on the patients' paths."""
    out = []
    for (mech, agent, eps, start), g in t.groupby(["mechanism", "agent", "eps", "start"]):
        row = {"mechanism": mech, "agent": agent, "eps": eps, "start": start, "seeds": len(g)}
        for x in TYPES:
            row[f"group_{x}"] = g[f"group_pooled_{x}"].mean()
            row[f"group_{x}_significant_seeds"] = int((g[f"group_pooled_{x}"] - g[f"group_pooled_{x}_ci95"] > 0).sum())
            row[f"whole_type_{x}"] = g[f"whole_type_pooled_{x}"].mean()
            row[f"agreement_{x}"] = g[f"agree_pooled_on_path_{x}"].mean()
        out.append(row)
    return pd.DataFrame(out)


def block_h(frozen, learning):
    """Frozen predictor (block H) against the predictor that keeps learning (block A), best-response Q, start
    accept, same training seeds; AUC of the learning predictor on the next round's risky offers to the unhealthy."""
    MD.extend(["## Block H: frozen ML predictor", ""])
    rows = []
    for eps, f in frozen.groupby("eps"):
        a = learning[(learning.eps == eps) & (learning.mechanism == "predictor") & (learning.agent == "best_response_q")
                     & (learning.start == "accept")]
        for name, g in [("predictor learning every round", a), ("predictor frozen (trained with tabular Q)", f)]:
            rows.append({"eps": eps, "predictor": name, "seeds": len(g), "congested_seeds": int(g["congested"].sum()),
                         "welfare_all": g["welfare_all"].mean(), "discard_risky": g["discard_risky"].mean()})
    save(pd.DataFrame(rows), "frozen_predictor", "ML predictor learning every round or frozen, best-response Q")
    aucs = []
    for cell in learning[learning.mechanism == "predictor"]["cell"]:
        path = RESULTS / "report_A" / "predictor" / f"{cell}.csv"
        if path.exists():
            sc = pd.read_csv(path)
            u = sc[(sc["patient_type"] == 1) & sc["risky"]].sort_values("round")
            defined = u.dropna(subset=["auc"])           # no AUC once nobody (or everybody) accepts
            row = learning[learning.cell == cell].iloc[0]
            aucs.append({"agent": row.agent, "eps": row.eps, "start": row.start,
                         "auc_last_defined": defined["auc"].iloc[-1] if len(defined) else np.nan,
                         "round_of_last_auc": defined["round"].iloc[-1] if len(defined) else np.nan,
                         "last_round": u["round"].iloc[-1], "accept_share_last_round": u["share_yes"].iloc[-1]})
    if aucs:
        save(pd.DataFrame(aucs).groupby(["agent", "eps", "start"]).agg(
                 seeds=("last_round", "size"), auc_last_defined=("auc_last_defined", "mean"),
                 seeds_with_auc=("auc_last_defined", "count"), round_of_last_auc=("round_of_last_auc", "mean"),
                 last_round=("last_round", "mean"), accept_share_last_round=("accept_share_last_round", "mean")).reset_index(),
             "predictor_auc", "ML predictor on the next round's risky offers to the unhealthy: last defined AUC (none once "
             "nobody accepts) and acceptance share in the last training round (mean over seeds)")


def block_a():
    t = load("report_A")
    if t.empty:
        MD.append("Block A: no cells yet.\n")
        return t
    frozen = t[t.frozen_mechanism]
    t = t[~t.frozen_mechanism]
    MD.extend(["## Block A: every agent under every mechanism", ""])
    s = summary_table(t, ["mechanism", "agent", "eps", "start"])
    save(s, "core_summary", "Core grid: mean and 95% CI over training seeds")
    save(wilcoxon_vs_fcfs(t), "core_wilcoxon", "Welfare gain over FCFS, paired over seeds (Wilcoxon)")
    save(agent_dependence(t), "agent_dependence", "Agent dependence: spread of welfare over the 4 agents")
    save(bellman_benchmark(t), "bellman_benchmark", "Learners against Bellman's best reply: small group, whole type, "
         "agreement (mean over seeds; significant: mean - 95% CI > 0)")
    figure_core(s)
    waits_and_cit(t)
    if not frozen.empty:
        block_h(frozen, t)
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
        if h.get("commit") not in args.commit or h.get("uncommitted changes") != "no":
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
    for ax, mech in zip(axes, ["fcfs", "pi", "lottery_10"]):
        for (agent, seed), g in r[r.mechanism == mech].groupby(["agent", "train_seed"]):
            ax.plot(g["round"], g["welfare_all"], label=f"{NAMES[agent]}, seed {seed}", lw=1)
        ax.axvline(30, color="grey", ls=":")
        ax.set_title(NAMES[mech])
        ax.set_xlabel("training round")
    axes[0].set_ylabel("welfare, all (training worlds)")
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- block D

def market_gain_spread(t):
    """Per market and mechanism: gain over FCFS with best-response Q, and spread (best - worst) of the 4 learners'
    welfare; the table and one figure (top: gain, bottom: spread; one column per mechanism)."""
    m = t.groupby(["agent", "risky_share", "unhealthy_share", "mechanism"])["welfare_all"].mean().reset_index()
    key = ["risky_share", "unhealthy_share"]
    br = m[m.agent == "best_response_q"].set_index(key + ["mechanism"])["welfare_all"]
    fcfs = br.xs("fcfs", level="mechanism")
    rows = []
    for (r, u, mech), g in m.groupby(key + ["mechanism"]):
        rows.append({"risky_share": r, "unhealthy_share": u, "mechanism": mech, "agents": len(g),
                     "gain_best_response_q": br.get((r, u, mech), np.nan) - fcfs.get((r, u), np.nan),
                     "spread": g["welfare_all"].max() - g["welfare_all"].min()})
    table = pd.DataFrame(rows)
    save(table.groupby("mechanism").agg(gain_mean=("gain_best_response_q", "mean"), gain_max=("gain_best_response_q", "max"),
                                        gain_min=("gain_best_response_q", "min"), spread_mean=("spread", "mean"),
                                        spread_max=("spread", "max")).reindex(MECHANISMS).dropna(how="all").reset_index(),
         "market_gain_spread", "Market maps (25 markets): gain over FCFS with best-response Q and spread over the 4 learners")
    table.to_csv(OUT / "market_gain_spread_per_market.csv", index=False)
    mechs = [x for x in MECHANISMS if x != "fcfs" and x in set(table.mechanism)]
    fig, axes = plt.subplots(2, len(mechs), figsize=(3 * len(mechs), 6), squeeze=False)
    for j, mech in enumerate(mechs):
        g = table[table.mechanism == mech]
        for i, (col, cmap, title) in enumerate([("gain_best_response_q", "Blues", "gain over FCFS, best-response Q"),
                                                ("spread", "Oranges", "spread over the 4 learners")]):
            grid = g.pivot(index="unhealthy_share", columns="risky_share", values=col)
            ax = axes[i][j]
            ax.imshow(grid.values, origin="lower", cmap=cmap, vmin=0, vmax=0.4)
            for a, u in enumerate(grid.index):
                for b, r in enumerate(grid.columns):
                    ax.text(b, a, f"{grid.iloc[a, b]:.2f}", ha="center", va="center", fontsize=6)
            if (0.5 in grid.columns) and (0.5 in grid.index):        # the base market
                ax.add_patch(plt.Rectangle((list(grid.columns).index(0.5) - 0.5, list(grid.index).index(0.5) - 0.5),
                                           1, 1, fill=False, lw=1.5))
            ax.set_xticks(range(len(grid.columns)))
            ax.set_xticklabels([f"{x:g}" for x in grid.columns], fontsize=7)
            ax.set_yticks(range(len(grid.index)))
            ax.set_yticklabels([f"{x:g}" for x in grid.index], fontsize=7)
            ax.set_title(f"{NAMES[mech]}: {title}", fontsize=7)
            if i == 1:
                ax.set_xlabel("share of risky kidneys", fontsize=7)
            if j == 0:
                ax.set_ylabel("share of unhealthy patients", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "market_gain_spread.png", dpi=150)
    plt.close(fig)


def block_d():
    t = load("report_D")
    if t.empty:
        MD.append("Block D: no cells yet.\n")
        return
    MD.extend(["## Block D: market maps", ""])
    market_gain_spread(t)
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


def verification(extra):
    """Surrogate check at 5 new markets: the design it recommends against FCFS, simulated with 3 training seeds."""
    path = RESULTS / "planner" / "verify_predictions.csv"
    if not path.exists() or extra.empty:
        return
    pred = pd.read_csv(path).replace({"fcfs_random_0": "random_order"})
    pred = pred.rename(columns={"pred_fcfs_random_0": "pred_random_order"})
    extra = extra[(extra.agent == "best_response_q") & (extra.start == "accept") & (extra.frozen_from == "")]
    rows = []
    for r in pred.itertuples():
        here = extra[np.isclose(extra.eps, r.eps) & np.isclose(extra.sr, r.sr) & np.isclose(extra.risky, r.risky)
                     & np.isclose(extra.unhealthy, r.unhealthy)]
        best = here[here.family == r.best]
        if r.best == "lottery":
            best = best[best.m == r.best_m]
        if r.best == "batch":
            best = best[best.k == r.best_k]
        fcfs = here[here.family == "fcfs"].set_index("train_seed")["welfare_all"]
        gain = (best.set_index("train_seed")["welfare_all"] - fcfs).dropna()
        if len(gain):
            rows.append({"unhealthy": r.unhealthy, "risky": r.risky, "sr": r.sr, "eps": r.eps,
                         "recommended": best.mechanism.iloc[0], "predicted_gain": getattr(r, f"pred_{r.best}"),
                         "simulated_gain": gain.mean(), "lowest_seed": gain.min(), "highest_seed": gain.max(),
                         "seeds": len(gain)})
    save(pd.DataFrame(rows), "surrogate_verification", "Surrogate verification at new markets (best-response Q): "
         "predicted and simulated gain over FCFS of the recommended design")


def seed_noise(t):
    """Replicated points (training seeds 1000, 3000, 5000): spread of welfare over seeds, and the winner's curse:
    welfare of the design that looks best at seed 1000, at that seed and at the two others."""
    r = t[(t.agent == "best_response_q") & (t.start == "accept") & (t.frozen_from == "")
          & t.train_seed.isin([1000, 3000, 5000])]
    wide = r.pivot_table(index=["point", "mechanism"], columns="train_seed", values="welfare_all").dropna()
    if wide.empty:
        return
    family = wide.index.get_level_values("mechanism").str.replace(r"\d+$", "", regex=True).str.rstrip("_")
    noise = wide.std(axis=1).groupby(family).agg(["mean", "max", "size"]).reset_index()
    noise.columns = ["mechanism", "sd_over_seeds_mean", "sd_over_seeds_max", "point_designs"]
    save(noise, "planner_seed_noise", "Planner: standard deviation of welfare (all) over 3 training seeds")
    chosen = wide.loc[wide.groupby(level="point")[1000].idxmax()]
    curse = pd.DataFrame([{"points": len(chosen), "welfare_at_selection_seed": chosen[1000].mean(),
                           "welfare_at_other_seeds": chosen[[3000, 5000]].mean(axis=1).mean(),
                           "overestimate": (chosen[1000] - chosen[[3000, 5000]].mean(axis=1)).mean()}])
    save(curse, "planner_winners_curse", "Planner: best design per point chosen at seed 1000, re-evaluated at seeds 3000, 5000")


def block_g():
    """Expiry x deterioration grid: outcomes per mechanism, learner, eps and eta; one figure per learner."""
    t = load("report_G")
    if t.empty:
        MD.append("Block G: no cells yet.\n")
        return
    MD.extend(["## Block G: expiry and deterioration", ""])
    s = t.groupby(["agent", "mechanism", "eta_paper", "eps"]).agg(
        seeds=("welfare_all", "size"), welfare_healthy=("welfare_healthy", "mean"),
        welfare_healthy_min=("welfare_healthy", "min"), welfare_healthy_max=("welfare_healthy", "max"),
        welfare_unhealthy=("welfare_unhealthy", "mean"), welfare_unhealthy_min=("welfare_unhealthy", "min"),
        welfare_unhealthy_max=("welfare_unhealthy", "max"), welfare_all=("welfare_all", "mean"),
        discard_risky=("discard_risky", "mean"), congested=("congested", "mean")).reset_index()
    s.to_csv(OUT / "eps_eta.csv", index=False)
    MD.extend([f"{len(s)} rows in eps_eta.csv (mean, min and max over training seeds).", ""])
    etas = sorted(s.eta_paper.unique())
    for agent in [a for a in AGENTS if a in set(s.agent)]:
        fig, axes = plt.subplots(3, len(etas), figsize=(3.2 * len(etas), 7.5), sharex=True, sharey="row", squeeze=False)
        for j, eta in enumerate(etas):
            for mech in MECHANISMS:
                g = s[(s.agent == agent) & (s.eta_paper == eta) & (s.mechanism == mech)].sort_values("eps")
                if g.empty:
                    continue
                x = np.arange(len(g))
                for i, y in enumerate(["welfare_healthy", "welfare_unhealthy"]):
                    below, above = (g[y] - g[f"{y}_min"]).clip(lower=0), (g[f"{y}_max"] - g[y]).clip(lower=0)
                    axes[i][j].errorbar(x, g[y], yerr=[below, above], marker="o", ms=3, lw=1, capsize=2,
                                        label=NAMES[mech])               # clip: rounding when all seeds agree
                axes[2][j].plot(x, 100 * g["discard_risky"], marker="o", ms=3, lw=1, label=NAMES[mech])
                axes[2][j].set_xticks(x)
                axes[2][j].set_xticklabels([f"{e:g}" for e in g.eps])
            axes[0][j].set_title(f"eta = {eta:g}")
            axes[2][j].set_xlabel("eps (expiry)")
        for i, name in enumerate(["welfare, healthy", "welfare, unhealthy", "risky kidneys discarded (%)"]):
            axes[i][0].set_ylabel(name)
        axes[0][-1].legend(fontsize=6)
        fig.suptitle(f"{NAMES[agent]}: mean over training seeds, bars from the lowest to the highest seed")
        fig.tight_layout()
        fig.savefig(OUT / f"eps_eta_{agent}.png", dpi=150)
        plt.close(fig)


def variability(stable, point_of):
    """Block I against the stable cells of block E, same markets, designs, agents and seed: welfare of each
    mechanism used everywhere, markets congested, and the best of the 7 designs per market."""
    v = load("planner_var")
    if v.empty:
        return
    v = v.rename(columns={"unhealthy_share": "unhealthy", "risky_share": "risky"})
    v["point"] = point_of(v)
    v = v[v.point.notna() & (v.train_seed == 1000) & (v.start == "accept") & (v.frozen_from == "")]
    keys = ["agent", "point", "mechanism"]
    pair = stable.merge(v[keys + ["welfare_all", "congested"]], on=keys, suffixes=("_stable", "_varying"))
    label = pair["mechanism"].astype(str)
    pair["family"] = np.select([label.str.startswith("batch"), label.str.startswith("lottery")], ["batch", "lottery"], label)
    rows = []
    for (agent, family), g in pair.groupby(["agent", "family"]):
        rows.append({"agent": agent, "mechanism": family, "markets": g.point.nunique(),
                     "welfare_stable": g.welfare_all_stable.mean(), "welfare_varying": g.welfare_all_varying.mean(),
                     "change": (g.welfare_all_varying - g.welfare_all_stable).mean(),
                     "congested_stable": int(g.congested_stable.sum()), "congested_varying": int(g.congested_varying.sum())})
    # best design: markets where every design of block I has its stable twin (6 designs when the lottery is FCFS)
    paired = pair.groupby(["agent", "point"]).mechanism.nunique()
    expected = v.groupby(["agent", "point"]).mechanism.nunique().reindex(paired.index)
    full = pair.set_index(["agent", "point"]).loc[paired[paired == expected].index].reset_index()
    for agent, g in full.groupby("agent"):
        best = g.groupby("point")[["welfare_all_stable", "welfare_all_varying"]].max()
        rows.append({"agent": agent, "mechanism": "best design per market", "markets": len(best),
                     "welfare_stable": best.welfare_all_stable.mean(), "welfare_varying": best.welfare_all_varying.mean(),
                     "change": (best.welfare_all_varying - best.welfare_all_stable).mean()})
    save(pd.DataFrame(rows), "variability", "Yearly variability (supply sd 0.2, patient mix sd 0.3) against the stable "
         "market, same 120 markets, designs, agents and training seed")


def planner():
    t = load("planner")
    if t.empty:
        MD.append("Planner: no cells yet.\n")
        return
    MD.extend(["## Planner and surrogate", ""])
    pts = pd.read_csv("cluster/jobs/planner_contexts.csv")      # the 120 markets (fixed input of the planner)
    key = lambda d: d[["unhealthy", "risky", "sr", "eps"]].round(3).astype(str).agg("|".join, axis=1)
    t = t.rename(columns={"unhealthy_share": "unhealthy", "risky_share": "risky"})
    t["point"] = key(t).map(dict(zip(key(pts), pts["point"])))
    label = t["mechanism"].astype(str)
    t["family"] = np.select([label.str.startswith("batch"), label.str.startswith("lottery")], ["batch", "lottery"], label)
    t["m"] = pd.to_numeric(np.where(t.family == "lottery", label.str.replace("lottery_", ""), np.nan), errors="coerce")
    t["k"] = pd.to_numeric(np.where(t.family == "batch", label.str.replace("batch", ""), np.nan), errors="coerce")
    t["frozen_from"] = t["frozen_from"].fillna("") if "frozen_from" in t else ""
    verification(t[t.point.isna()])                         # new markets, not grid points
    t = t[t.point.notna()]
    seed_noise(t)
    main = t[(t.train_seed == 1000) & (t.start == "accept") & (t.frozen_from == "")].copy()
    variability(main, lambda d: key(d).map(dict(zip(key(pts), pts["point"]))))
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

def section(name, block, *inputs):
    """Run one block of the report; if one of its tables fails (usually too few cells) it stops with a note."""
    try:
        return block(*inputs)
    except (KeyError, ValueError, IndexError) as error:
        note = f"{name}: stopped at one of its tables, usually for lack of cells ({type(error).__name__}: {error})"
        print(note)
        MD.append(note + "\n")
        return pd.DataFrame()


core = section("Block A", block_a)
section("Block B", block_b)
section("Block C", block_c)
section("Block D", block_d)
section("Block F", block_f, core)
section("Block G", block_g)
section("Planner", planner)
MD.extend(["## Refused cells", "", f"{len(REFUSED)} cell files not made by commit {args.commit} with a clean tree "
           "(not used)." + ("" if not REFUSED else " First ones:"), ""]
          + [f"- {f}: {why}" for f, why in REFUSED[:20]])
(OUT / "REPORT.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
print(f"{OUT}/: {len(list(OUT.glob('*.csv')))} tables, {len(list(OUT.glob('*.png')))} figures; "
      f"{len(REFUSED)} cells refused")
