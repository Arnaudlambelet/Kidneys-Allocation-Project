"""Yearly kidney-supply variability: summary table and figures of the cells run with
experiments/scenarios.py --kidney-rate-sd ... --out supply.

    python experiments/plot_supply.py            # results/supply/*.csv and results/supply/years/*.csv

Every number is the mean over the training seeds of the mean over the 5 evaluation worlds (start accept).
A year is congested when more than half of the risky kidneys arriving in it are discarded; per world after
the warm-up we count the share of congested years and the switches between the two regimes (a world that
tips in a bad year and recovers has 2 switches). Figures in results/supply/figures/:
  supply_vs_sd_eps<E>                  welfare (healthy, unhealthy) and risky discards vs sd, per mechanism
                                       and agent (solid: independent, dashed: mix, hollow: sd 0.2 with AR 0.5)
  supply_years_eps<E>_<agent>_<supply> the supply factors of evaluation world 0, and the share of risky
                                       kidneys discarded each year in that world under every mechanism
                                       (training seed 1000; the same world for every mechanism)
"""
import glob
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from kidneysim.output import recorded_output, save_result

# categorical slots of the reference palette, fixed order; markers so colour is never alone
MECHANISMS = {"fcfs": ("FCFS", "#257de0", "o"), "batch10": ("batch, k = 10", "#f47230", "s"),
              "oracle": ("oracle screening", "#00b894", "D"), "pi": ("AJQ's Pi", "#f2a600", "^"),
              "fcfs_first_10": ("first 10 FCFS", "#008a17", "P")}
AGENTS = {"threshold": "threshold learner", "bandit": "bandit"}
MEASURES = {"welfare_healthy": "welfare, healthy", "welfare_unhealthy": "welfare, unhealthy",
            "discard_risky": "risky kidneys discarded"}
WARMUP = 25.0       # level1.yaml
DIR = Path("results") / "supply"
OUT = DIR / "figures"
SUPPLY = ["kidney_rate_sd", "kidney_rate_mode", "kidney_rate_ar"]


def regimes(years):
    """Per world after the warm-up: share of congested years and number of switches between regimes."""
    late = years[years.year >= WARMUP].sort_values("year")
    congested = late.discard_risky > 0.5
    g = congested.groupby(late.seed)
    return pd.DataFrame({"congested_years": g.mean(),
                         "switches": g.apply(lambda c: int((c.values[1:] != c.values[:-1]).sum()))})


def load():
    """The cells (one row each, with the mean regime statistics of their worlds) and their yearly tables."""
    cells = pd.concat([pd.read_csv(f) for f in glob.glob(str(DIR / "eps*.csv"))], ignore_index=True)
    years = {}
    for i, cell in cells.cell.items():
        path = DIR / "years" / f"{cell}.csv"
        if path.exists():
            years[cell] = pd.read_csv(path)
            r = regimes(years[cell])
            cells.loc[i, "congested_years"] = r.congested_years.mean()
            cells.loc[i, "switches"] = r.switches.mean()
    return cells, years


def by_setting(cells):
    """Mean over training seeds per (eps, agent, supply setting, mechanism)."""
    keys = ["eps", "agent"] + SUPPLY + ["mechanism"]
    g = cells.groupby(keys)
    out = g[list(MEASURES) + ["wait_safe", "congested_years", "switches"]].mean()
    out["seeds"] = g["train_seed"].nunique()
    out["worlds_congested"] = g["discards_per_world"].apply(
        lambda s: f"{sum(float(x) > 0.5 for w in s for x in w.split())}/{sum(len(w.split()) for w in s)}")
    return out.reset_index()


def style(ax):
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#555555", labelsize=8)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}.png and .pdf")


def plot_vs_sd(table, eps):
    """Rows: agents; columns: welfare healthy, welfare unhealthy, risky discards; x: sd."""
    t = table[table.eps == eps]
    fig, axes = plt.subplots(len(AGENTS), len(MEASURES), figsize=(12, 3.4 * len(AGENTS)), squeeze=False)
    for i, (agent, agent_label) in enumerate(AGENTS.items()):
        for k, (measure, label) in enumerate(MEASURES.items()):
            ax = axes[i, k]
            for mech, (name, colour, marker) in MECHANISMS.items():
                m = t[(t.agent == agent) & (t.mechanism == mech)]
                base = m[m.kidney_rate_sd == 0]
                for mode, dash in [("independent", "-"), ("mix", "--")]:
                    line = pd.concat([base, m[(m.kidney_rate_mode == mode) & (m.kidney_rate_ar == 0)
                                              & (m.kidney_rate_sd > 0)]]).sort_values("kidney_rate_sd")
                    ax.plot(line.kidney_rate_sd, line[measure], dash, color=colour, marker=marker, markersize=5,
                            linewidth=1.5, label=name if mode == "independent" else None)
                ar = m[m.kidney_rate_ar > 0]
                ax.plot(ar.kidney_rate_sd, ar[measure], marker, color=colour, markerfacecolor="white",
                        markersize=8, markeredgewidth=1.5)
            ax.set_xticks([0, 0.1, 0.2, 0.3])
            ax.set_title(f"{label} ({agent_label})", fontsize=9, color="#222222")
            if measure == "discard_risky":
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            if i == len(AGENTS) - 1:
                ax.set_xlabel("sd of the log of the yearly supply factor", fontsize=8, color="#555555")
            style(ax)
    handles = axes[0, 0].get_legend_handles_labels()[0]
    handles += [plt.Line2D([], [], color="#555555", linestyle="-", label="independent"),
                plt.Line2D([], [], color="#555555", linestyle="--", label="mix (total fixed)"),
                plt.Line2D([], [], color="#555555", marker="o", linestyle="", markerfacecolor="white",
                           label="independent, AR 0.5")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Yearly kidney-supply variability, eps {eps:g}, eta_paper 1 (mean over training seeds)", fontsize=10)
    fig.tight_layout()
    save(fig, f"supply_vs_sd_eps{eps:g}")


def plot_years(cells, years, eps, agent, sd, mode, ar, world=0, seed=1000):
    """Top: the supply factors of one evaluation world; below: its yearly risky discards per mechanism."""
    pick = cells[(cells.eps == eps) & (cells.agent == agent) & (cells.kidney_rate_sd == sd)
                 & (cells.kidney_rate_mode == mode) & (cells.kidney_rate_ar == ar) & (cells.train_seed == seed)]
    runs = {m: years[c][years[c].seed == world] for c, m in zip(pick.cell, pick.mechanism) if c in years}
    if not runs:
        return
    mechs = [m for m in MECHANISMS if m in runs]
    fig, axes = plt.subplots(1 + len(mechs), 1, figsize=(9, 1.6 * (1 + len(mechs))), sharex=True)
    first = runs[mechs[0]]
    axes[0].plot(first.year + 0.5, first.factor_safe, color="#555555", linewidth=1.5, label="safe")
    axes[0].plot(first.year + 0.5, first.factor_risky, color="#222222", linewidth=1.5, linestyle="--", label="risky")
    axes[0].axhline(1, color="#999999", linewidth=0.8)
    axes[0].set_ylabel("supply factor", fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    for ax, mech in zip(axes[1:], mechs):
        name, colour, marker = MECHANISMS[mech]
        r = runs[mech]
        ax.plot(r.year + 0.5, r.discard_risky, color=colour, marker=marker, markersize=4, linewidth=1.5)
        ax.set_ylim(-0.05, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel(name, fontsize=8)
    for ax in axes:
        ax.axvspan(0, WARMUP, color="#f2f2f2", zorder=0)
        style(ax)
    axes[-1].set_xlabel("calendar year (grey: warm-up, not measured)", fontsize=8, color="#555555")
    label = f"sd {sd:g}, {mode}" + (f", AR {ar:g}" if ar else "")
    fig.suptitle(f"Risky kidneys discarded per year, evaluation world {world} ({label}; eps {eps:g}, "
                 f"{AGENTS[agent]}, training seed {seed})", fontsize=9)
    fig.tight_layout()
    save(fig, f"supply_years_eps{eps:g}_{agent}_sd{sd:g}_{mode}" + (f"_ar{ar:g}" if ar else ""))


def report(table):
    print("Yearly kidney-supply variability (scenarios.py --out supply): eta_paper 1, start accept, 500 patients/year.\n"
          "welfare healthy / unhealthy, risky discarded, T_safe: mean over training seeds of the 5 evaluation worlds;\n"
          "worlds congested: worlds with > 50% risky discarded over all training seeds; congested years: share of the\n"
          "post-warm-up years with > 50% risky discarded; switches: regime changes per world (tip and recover = 2).")
    for key, block in table.groupby(["eps", "agent"] + SUPPLY, sort=True):
        eps, agent, sd, mode, ar = key
        print(f"\n=== eps {eps:g}, {agent}, sd {sd:g}" + ("" if sd == 0 else f", {mode}") + (f", AR {ar:g}" if ar else "")
              + " ===")
        print(f"{'mechanism':<16}{'seeds':>6}{'welfare h / u':>17}{'risky disc':>11}{'T_safe':>8}"
              f"{'worlds congested':>18}{'congested years':>17}{'switches':>10}")
        block = block.set_index("mechanism").reindex([m for m in MECHANISMS if m in set(block.mechanism)])
        for mech, r in block.iterrows():
            print(f"{mech:<16}{r['seeds']:>6}{r['welfare_healthy']:>9.3f} / {r['welfare_unhealthy']:.3f}"
                  f"{100 * r['discard_risky']:>10.1f}%{r['wait_safe']:>8.2f}{r['worlds_congested']:>18}"
                  f"{100 * r['congested_years']:>16.0f}%{r['switches']:>10.2f}")


if __name__ == "__main__":
    cells, years = load()
    table = by_setting(cells)
    with recorded_output() as out:
        report(table)
    save_result("supply_summary", out.text(), script="supply", table=table)
    for eps in sorted(table.eps.unique()):
        plot_vs_sd(table, eps)
        for agent in AGENTS:
            for sd, mode, ar in [(0.3, "independent", 0.0), (0.3, "mix", 0.0), (0.2, "independent", 0.5)]:
                plot_years(cells, years, eps, agent, sd, mode, ar)
