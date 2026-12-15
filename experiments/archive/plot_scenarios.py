"""Figures of the scenario grid in AJQ units (experiments/scenarios.py --eps), from the merged summary.

    python experiments/scenarios.py --summary      # first: results/scenarios/scenarios_summary.csv
    python experiments/plot_scenarios.py

One figure per measure (welfare of the unhealthy, share of risky kidneys discarded) against eps,
one line per mechanism, one panel per eta_paper. Cells: expiry given by --eps, start accept,
level1.yaml's s + r, r / (s + r) and unhealthy share. Each point is the mean over the 5 evaluation
worlds of the threshold learner's frozen rule. Saved in results/figures/ (PNG and PDF).
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# fixed colour and marker per mechanism (categorical palette order; markers so colour is not alone)
MECHANISMS = {"fcfs": ("FCFS", "#257de0", "o"), "batch10": ("batch, k = 10", "#f47230", "s"),
              "oracle": ("oracle screening", "#00b894", "D"), "pi": ("AJQ's Pi", "#f2a600", "^"),
              "fcfs_random_0": ("random order", "#ee7fac", "v")}
MEASURES = {"welfare_unhealthy": ("welfare of the unhealthy (mean utility)", 1.0),
            "discard_risky": ("risky kidneys discarded (%)", 100.0)}


def load():
    """The eps cells at the default setting, start accept."""
    t = pd.read_csv("results/scenarios/scenarios_summary.csv")
    t = t[t["eps"].notna() & (t["start"] == "accept") & t["mechanism"].isin(MECHANISMS)]
    default = (t["sr"].round(6) == 0.8) & (t["risky_share"].round(6) == 0.5) & (t["unhealthy_share"].round(6) == 0.5)
    return t[default]


def figure(t, measure):
    """One panel per eta_paper: the measure against eps, one line per mechanism."""
    label, scale = MEASURES[measure]
    etas = sorted(t["eta_paper"].unique())
    fig, axes = plt.subplots(1, len(etas), figsize=(3.2 * len(etas), 3.4), sharey=True)
    for ax, eta in zip(axes, etas):
        for mech, (name, colour, marker) in MECHANISMS.items():
            rows = t[(t["eta_paper"] == eta) & (t["mechanism"] == mech)].sort_values("eps")
            ax.plot(rows["eps"], scale * rows[measure], color=colour, marker=marker, markersize=6,
                    linewidth=2, label=name)
        ax.set_xscale("log")
        eps_values = sorted(t["eps"].unique())
        ax.set_xticks(eps_values)
        ax.set_xticklabels([f"{e:g}" for e in eps_values])
        ax.minorticks_off()
        ax.set_title(f"eta_paper = {eta:g}", fontsize=10)
        ax.set_xlabel("eps (mass of declines before expiry)")
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#555555", labelsize=8)
    axes[0].set_ylabel(label)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(MECHANISMS), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = Path("results") / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"scenarios_{measure}_vs_eps.{suffix}", dpi=200)
    plt.close(fig)
    print(f"saved {out / f'scenarios_{measure}_vs_eps.png'} (and .pdf)")


if __name__ == "__main__":
    cells = load()
    if cells.empty:
        sys.exit("no eps cells in results/scenarios/scenarios_summary.csv: run the grid and --summary first")
    print(f"{len(cells)} cells: eps {sorted(cells['eps'].unique())}, eta_paper {sorted(cells['eta_paper'].unique())}")
    for measure in MEASURES:
        figure(cells, measure)
