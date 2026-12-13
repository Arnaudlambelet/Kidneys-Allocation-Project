"""Final grid: one mechanism x agent table with statistics over training seeds, paired differences
against FCFS, two figures and REPORT.md.

    python experiments/final_summary.py            # results/final (cells saved by scenarios.py --out final)
    python experiments/final_summary.py --market   # also the market map M1 (results/final/m1)

Every cell is evaluated on the same 5 worlds (seeds 0-4), so two mechanisms with the same agent and
training seed are compared on identical worlds: differences against FCFS are paired seed by seed.
Mean and 95% CI (Student t) over training seeds. congested: more than half of the risky kidneys
discarded (mean over the 5 worlds). significant small group: the 3% group on the pooled best response
gains with mean - CI > 0 (unhealthy; healthy in the CSV).
"""
import argparse
import glob
import re
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from kidneysim.output import recorded_output, save_result

OUT = Path("results/final")
MECHANISMS = ["fcfs", "batch10", "oracle", "predictor", "pi", "fcfs_random_0", "fcfs_first_10"]
AGENTS = {"threshold": ("threshold", "#257de0"), "bandit": ("bandit", "#f47230"),
          "best_response": ("best-response Q", "#00b894")}
MEASURES = ["welfare_healthy", "welfare_unhealthy", "welfare_all", "discard_risky", "congested",
            "group_pooled_unhealthy", "group_significant", "whole_type_pooled_unhealthy",
            "agree_pooled_on_path_unhealthy", "recipient_rank_mean", "rounds", "seconds"]
DIFFERENCES = ["welfare_healthy", "welfare_unhealthy", "welfare_all", "discard_risky"]


def load(folder):
    """Every saved cell of a folder, with the agent name of this grid."""
    files = [f for f in glob.glob(str(folder / "eps*.csv"))]
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t["agent"] = np.where(t["qlearning_target"] == "best_response", "best_response", t["agent"])
    t["congested"] = (t["discard_risky"] > 0.5).astype(float)
    t["group_significant"] = (t["group_pooled_unhealthy"] - t["group_pooled_unhealthy_ci95"] > 0).astype(float)
    return t


def mean_ci(x):
    """Mean and 95% CI half-width (Student t) of a sample."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (x.mean() if len(x) else np.nan), np.nan
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def table(t):
    """Mean and CI over seeds of every measure, per agent x mechanism x eps x start."""
    rows = []
    for (agent, mech, eps, start), g in t.groupby(["agent", "mechanism", "eps", "start"]):
        row = {"agent": agent, "mechanism": mech, "eps": eps, "start": start, "seeds": g["train_seed"].nunique()}
        for m in MEASURES:
            row[m], row[f"{m}_ci95"] = mean_ci(g[m])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["order"] = out["mechanism"].map(MECHANISMS.index)
    return out.sort_values(["eps", "start", "agent", "order"]).drop(columns="order").reset_index(drop=True)


def paired(t):
    """Mechanism minus FCFS, same agent, eps, start and training seed: mean, CI, paired t-test and
    Wilcoxon signed-rank p-values."""
    rows = []
    keys = ["agent", "eps", "start", "train_seed"]
    fcfs = t[t["mechanism"] == "fcfs"].set_index(keys)
    for (agent, mech, eps, start), g in t[t["mechanism"] != "fcfs"].groupby(["agent", "mechanism", "eps", "start"]):
        g = g.set_index(keys)
        both = g.index.intersection(fcfs.index)
        for m in DIFFERENCES:
            d = (g.loc[both, m] - fcfs.loc[both, m]).values
            mean, ci = mean_ci(d)
            t_p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 and np.std(d) > 0 else np.nan
            w_p = stats.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else np.nan
            rows.append({"agent": agent, "mechanism": mech, "eps": eps, "start": start, "measure": m,
                         "pairs": len(d), "difference": mean, "ci95": ci, "t_test_p": t_p, "wilcoxon_p": w_p})
    out = pd.DataFrame(rows)
    out["order"] = out["mechanism"].map(MECHANISMS.index)
    return out.sort_values(["measure", "eps", "start", "agent", "order"]).drop(columns="order").reset_index(drop=True)


def print_table(s):
    for (eps, start), block in s.groupby(["eps", "start"], sort=False):
        print(f"\n=== eps {eps:g}, start {start} ===")
        print(f"{'agent':<17}{'mechanism':<15}{'seeds':>6}{'welfare healthy':>18}{'welfare unhealthy':>18}"
              f"{'welfare all':>16}{'risky disc':>14}{'congested':>10}{'small group':>18}{'signif.':>8}"
              f"{'whole type':>17}{'agree':>7}{'rank':>7}")
        for _, r in block.iterrows():
            pm = lambda m, f=".3f": f"{r[m]:{f}} +- {r[m + '_ci95']:.3f}"
            print(f"{AGENTS[r['agent']][0]:<17}{r['mechanism']:<15}{r['seeds']:>6}{pm('welfare_healthy'):>18}"
                  f"{pm('welfare_unhealthy'):>18}{pm('welfare_all'):>16}"
                  f"{100 * r['discard_risky']:>8.1f}% +- {100 * r['discard_risky_ci95']:>2.0f}"
                  f"{r['congested']:>10.0%}{pm('group_pooled_unhealthy', '+.3f'):>18}{r['group_significant']:>8.0%}"
                  f"{pm('whole_type_pooled_unhealthy', '+.3f'):>17}{r['agree_pooled_on_path_unhealthy']:>7.0%}"
                  f"{r['recipient_rank_mean']:>7.1f}")


def print_paired(d):
    for measure, block in d.groupby("measure", sort=False):
        print(f"\n=== {measure}: mechanism minus FCFS (same agent and training seed, same worlds) ===")
        print(f"{'eps':>5} {'start':<7}{'agent':<17}{'mechanism':<15}{'pairs':>6}{'difference':>20}"
              f"{'t-test p':>10}{'Wilcoxon p':>12}")
        for _, r in block.iterrows():
            print(f"{r['eps']:>5g} {r['start']:<7}{AGENTS[r['agent']][0]:<17}{r['mechanism']:<15}{r['pairs']:>6}"
                  f"{r['difference']:>+11.3f} +- {r['ci95']:.3f}{r['t_test_p']:>10.3g}{r['wilcoxon_p']:>12.3g}")


def archive(path):
    """Move an older version of a file to results/archive (save_result does this for .txt and .csv)."""
    if path.exists():
        stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d_%H-%M-%S")
        Path("results/archive").mkdir(parents=True, exist_ok=True)
        path.rename(Path("results/archive") / f"final_{path.stem}_{stamp}{path.suffix}")


def style(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#555555", labelsize=8)


def welfare_figure(s):
    """Welfare of the unhealthy with 95% CI over seeds: mechanisms on x, one colour per agent,
    one panel per eps (start accept filled, start refuse open)."""
    eps_values = sorted(s["eps"].unique())
    fig, axes = plt.subplots(1, len(eps_values), figsize=(6 * len(eps_values), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(MECHANISMS))
    for ax, eps in zip(axes, eps_values):
        for i, (agent, (label, colour)) in enumerate(AGENTS.items()):
            for k, start in enumerate(("accept", "refuse")):
                r = s[(s["eps"] == eps) & (s["agent"] == agent) & (s["start"] == start)].set_index("mechanism")
                r = r.reindex(MECHANISMS)
                shift = (i - 1) * 0.24 + (k - 0.5) * 0.09
                ax.errorbar(x + shift, r["welfare_unhealthy"], yerr=r["welfare_unhealthy_ci95"], fmt="o",
                            color=colour, markersize=5, linewidth=1.5, capsize=2,
                            markerfacecolor=colour if start == "accept" else "white",
                            label=f"{label}, start {start}")
        ax.set_xticks(x)
        ax.set_xticklabels(MECHANISMS, rotation=30, ha="right")
        ax.set_title(f"eps = {eps:g}", fontsize=10, color="#222222")
        style(ax)
    axes[0].set_ylabel("welfare of the unhealthy (95% CI over seeds)", fontsize=9, color="#555555")
    axes[-1].legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        archive(OUT / f"welfare_unhealthy.{ext}")
        fig.savefig(OUT / f"welfare_unhealthy.{ext}", dpi=150)
    plt.close(fig)


def predictor_figure():
    """Predictor AUC on the next round's offers, per training round: one panel per agent,
    one line per patient type and kidney type (mean over cells, eps and starts pooled)."""
    files = glob.glob(str(OUT / "predictor" / "eps*.csv"))
    if not files:
        return None
    parts = []
    for f in files:
        p = pd.read_csv(f)
        name = Path(f).stem
        p["agent"] = ("best_response" if "best_response" in name else "bandit" if "_bandit" in name else "threshold")
        p["eps"] = float(re.match(r"eps([0-9.]+)_", name).group(1))
        parts.append(p)
    p = pd.concat(parts, ignore_index=True)
    fig, axes = plt.subplots(1, len(AGENTS), figsize=(13, 3.5), sharey=True)
    lines = {(0, False): ("healthy, safe", "#257de0"), (0, True): ("healthy, risky", "#f47230"),
             (1, False): ("unhealthy, safe", "#00b894"), (1, True): ("unhealthy, risky", "#f2a600")}
    for ax, (agent, (label, _)) in zip(axes, AGENTS.items()):
        a = p[p["agent"] == agent]
        for (j, risky), (name, colour) in lines.items():
            g = a[(a["patient_type"] == j) & (a["risky"] == risky)].groupby("round")["auc"]
            if len(g):
                m = g.mean()
                ax.plot(m.index, m.values, color=colour, linewidth=2, marker="o", markersize=4, label=name)
        ax.set_title(label, fontsize=10, color="#222222")
        ax.set_xlabel("training round (scored on its offers)", fontsize=8, color="#555555")
        style(ax)
    axes[0].set_ylabel("AUC on the next round's offers", fontsize=9, color="#555555")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        archive(OUT / f"predictor_auc.{ext}")
        fig.savefig(OUT / f"predictor_auc.{ext}", dpi=150)
    plt.close(fig)
    last = p.loc[p.groupby(["agent", "eps", "patient_type", "risky"])["round"].transform("max") == p["round"]]
    return last.groupby(["agent", "eps", "patient_type", "risky"])[["n", "share_yes", "auc", "accuracy", "brier"]].mean()


def market(folder):
    """Market map M1 (best-response agent, eps 0.1): mean over seeds per composition and mechanism."""
    t = load(folder)
    keys = ["mechanism", "risky_share", "unhealthy_share"]
    g = t.groupby(keys).agg(seeds=("train_seed", "nunique"), welfare_unhealthy=("welfare_unhealthy", "mean"),
                            welfare_all=("welfare_all", "mean"), discard_risky=("discard_risky", "mean"),
                            congested=("congested", "mean"), group_significant=("group_significant", "mean"))
    g = g.reset_index()
    print(f"\nMarket map M1: best-response agent, eps 0.1, {len(t)} cells (mean over training seeds)")
    for m in ("welfare_unhealthy", "welfare_all", "discard_risky"):
        for mech, block in g.groupby("mechanism"):
            print(f"\n{m}, {mech} (rows: risky share r / (s + r); columns: unhealthy share)")
            print(block.pivot(index="risky_share", columns="unhealthy_share", values=m).round(3).to_string())
    return g


def progress():
    """Cells done and failed, process time and wall time, from the runner's log."""
    lines = (OUT / "progress.txt").read_text().splitlines() if (OUT / "progress.txt").exists() else []
    done = [l for l in lines if " done " in l]
    failed = [l for l in lines if " FAILED " in l]
    # a relaunched cell that was already saved is skipped in a second: keep each cell's longest run
    seconds = {}
    for l in done:
        block, s, name = re.search(r" done (\S+) (\d+) s (.*)$", l).groups()
        seconds[(block, name)] = max(seconds.get((block, name), 0), int(s))
    times = [datetime.strptime(l[:19], "%Y-%m-%d %H:%M:%S") for l in done + failed]
    wall = (max(times) - min(times)).total_seconds() if times else 0
    return len(seconds), len(failed), sum(seconds.values()), wall, failed


parser = argparse.ArgumentParser()
parser.add_argument("--market", action="store_true", help="also summarize results/final/m1")
args = parser.parse_args()

if __name__ == "__main__":
    t = load(OUT)
    s, d = table(t), paired(t)
    with recorded_output() as out:
        print(__doc__.split("\n\n", 2)[2].strip())
        print(f"\n{len(t)} cells: agents {', '.join(sorted(t['agent'].unique()))}; training seeds "
              f"{', '.join(str(x) for x in sorted(t['train_seed'].unique()))}")
        print_table(s)
    save_result("summary", out.text(), script="final", table=s)
    with recorded_output() as out:
        print_paired(d)
    save_result("paired_vs_fcfs", out.text(), script="final", table=d)
    welfare_figure(s)
    auc = predictor_figure()
    if auc is not None:
        with recorded_output() as out:
            print("Predictor on the next round's offers, last training round (mean over cells):")
            print(auc.round(3).to_string())
        save_result("predictor_scores", out.text(), script="final", table=auc.reset_index())
    m1 = None
    if args.market and glob.glob(str(OUT / "m1" / "eps*.csv")):
        with recorded_output() as out:
            m1 = market(OUT / "m1")
        save_result("market_m1", out.text(), script="final", table=m1)

    done, failed, seconds, wall, failures = progress()
    expected = sum(1 for _ in open(OUT / "jobs_main.txt"))
    w = s.pivot_table(index=["eps", "start", "mechanism"], columns="agent", values="welfare_unhealthy")
    report = [f"# Final grid: mechanisms x agents (level 1, eta_paper 1, 500 patients/year)", "",
              f"Generated {datetime.now():%Y-%m-%d %H:%M}. Cells done {done}, failed {len(failures)}, "
              f"main grid {len(t)} of {expected} cells; process time {seconds / 3600:.1f} h, wall time {wall / 3600:.1f} h.",
              "", "Agents: threshold (Monte Carlo, lambda = 1 target, no exploration); bandit (Hedge, late explorers "
              "5%); best-response Q (Arnaud's update: max target, fitted Q-iteration, double Q; explorers 2.5% "
              "refusing risky kidneys from arrival, fixed share; random declines 10% x 0.7 per round).",
              "Mechanisms: " + ", ".join(MECHANISMS) + ". eps 0.1 and 0.46, starts accept and refuse; "
              "5 evaluation worlds (seeds 0-4), identical for every cell, so differences are paired.", "",
              "## Welfare of the unhealthy (mean over training seeds)", "", "```", w.round(3).to_string(), "```", "",
              "Full table with CIs, congestion and small-group shares: `summary.txt` / `summary.csv`. "
              "Paired differences vs FCFS with t-test and Wilcoxon p-values: `paired_vs_fcfs.txt` / `.csv`.", "",
              "Figures: `welfare_unhealthy.png` (CI bars, one colour per agent, one panel per eps), "
              "`predictor_auc.png` (AUC per training round on the next round's offers)."]
    if auc is not None:
        report += ["", "## Predictor, last round, held out in time", "", "```", auc.round(3).to_string(), "```"]
    if m1 is not None:
        report += ["", f"## Market map M1 (best-response Q, eps 0.1): see `market_m1.txt`"]
    if failures:
        report += ["", "## Failed cells", ""] + [f"- {l}" for l in failures]
    archive(OUT / "REPORT.md")
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")
    print(f"cells done {done}, failed {len(failures)}, process time {seconds / 3600:.1f} h, "
          f"wall time {wall / 3600:.1f} h; REPORT.md written")
