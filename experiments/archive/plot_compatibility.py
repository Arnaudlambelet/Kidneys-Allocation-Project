"""Blood-group and crossmatch compatibility: summary table and figures of the cells run with
experiments/scenarios.py --abo-rule ... --out compatibility.

    python experiments/plot_compatibility.py            # results/compatibility/*.csv

Settings: off (no compatibility), identical + crossmatch + permissible (the reference rule),
compatible + crossmatch (counterfactual). Every number is the mean over the training seeds of the
mean over the 5 evaluation worlds (threshold learner, start accept). Figures in results/figures/:
  compatibility_matrix             donor x recipient: which pairs each ABO rule allows
  compatibility_welfare_heatmap    welfare of the unhealthy, blood group x mechanism, per setting and eps
  compatibility_groups_eps<E>      waits and share transplanted per blood group and per cPRA bin
  compatibility_o_gap              O minus the other blood groups, per mechanism (identical vs compatible)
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
from kidneysim.compatibility import BLOOD_GROUPS, BIOLOGICAL, CPRA_BINS
from kidneysim.output import recorded_output, save_result

# categorical slots of the reference palette, fixed order; markers so colour is never alone
MECHANISMS = {"fcfs": ("FCFS", "#257de0", "o"), "batch10": ("batch, k = 10", "#f47230", "s"),
              "oracle": ("oracle screening", "#00b894", "D"), "pi": ("AJQ's Pi", "#f2a600", "^"),
              "fcfs_random_0": ("random order", "#ee7fac", "v"), "fcfs_first_10": ("first 10 FCFS", "#008a17", "P")}
SETTINGS = {"off": ("off", "#257de0", "o"),
            "identical": ("identical + crossmatch + permissible", "#f47230", "s"),
            "compatible": ("compatible + crossmatch", "#00b894", "D")}
CPRA = [name for name, _, _ in CPRA_BINS]
OUT = Path("results") / "figures"


def load():
    """One row per (eps, mechanism, setting): the mean over training seeds, and how many seeds
    ended uncongested."""
    files = [f for f in glob.glob("results/compatibility/eps*.csv")]
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # the calibration check (--patient-blood donor) is not part of the main grid
    t = t[t["patient_blood"].fillna("list") == "list"] if "patient_blood" in t else t
    t["setting"] = t["abo_rule"].map({"off": "off", "identical": "identical", "compatible": "compatible"})
    numeric = t.select_dtypes("number").columns.drop(["eps", "train_seed"], errors="ignore")
    g = t.groupby(["eps", "mechanism", "setting"])
    out = g[list(numeric)].mean()
    out["seeds"] = g["train_seed"].nunique()
    out["uncongested"] = g["regime"].apply(lambda r: int((r == "uncongested").sum()))
    return out.reset_index(), t


def style(ax):
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#555555", labelsize=8)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=200)
    plt.close(fig)
    print(f"saved {OUT / name}.png (and .pdf)")


def matrix_figure(kidney_shares, patient_shares):
    """Donor x recipient: allowed under identical (diagonal), added by compatible, added for
    cPRA >= 98% under permissible."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    colours = {"identical": "#257de0", "compatible only": "#9dc8f7", "not allowed": "#ffffff"}
    for k in range(4):
        for p in range(4):
            kind = "identical" if k == p else ("compatible only" if BIOLOGICAL[k, p] else "not allowed")
            ax.add_patch(plt.Rectangle((p, k), 1, 1, facecolor=colours[kind], edgecolor="#cccccc"))
            text = {"identical": "same group", "compatible only": "compatible\n(permissible\nif cPRA ≥ 98%)",
                    "not allowed": "-"}[kind]
            ax.text(p + 0.5, k + 0.5, text, ha="center", va="center", fontsize=7,
                    color="#ffffff" if kind == "identical" else "#333333")
    ax.set_xlim(0, 4), ax.set_ylim(4, 0)
    ax.set_xticks(np.arange(4) + 0.5)
    ax.set_xticklabels([f"{g}\n{100 * patient_shares[g]:.0f}%" for g in BLOOD_GROUPS])
    ax.set_yticks(np.arange(4) + 0.5)
    ax.set_yticklabels([f"{g} {100 * kidney_shares[g]:.0f}%" for g in BLOOD_GROUPS])
    ax.set_xlabel("recipient blood group (share of patients)")
    ax.set_ylabel("donor blood group (share of kidneys)")
    ax.set_title("Which kidney may be offered to whom", fontsize=10)
    ax.tick_params(length=0, labelsize=8)
    fig.tight_layout()
    save(fig, "compatibility_matrix")


def heatmap_figure(s):
    """Welfare of the unhealthy, blood group (columns) x mechanism (rows), one panel per setting and eps."""
    eps_values = sorted(s["eps"].unique())
    fig, axes = plt.subplots(len(eps_values), 3, figsize=(12, 3.6 * len(eps_values)), squeeze=False,
                             gridspec_kw={"hspace": 0.45})
    mechs = [m for m in MECHANISMS if m in set(s["mechanism"])]
    cols = [f"welfare_unhealthy_blood_{g}" for g in BLOOD_GROUPS]
    vmin, vmax = s[cols].min().min(), s[cols].max().max()
    for r, eps in enumerate(eps_values):
        for c, setting in enumerate(SETTINGS):
            ax = axes[r][c]
            rows = s[(s["eps"] == eps) & (s["setting"] == setting)].set_index("mechanism")
            values = np.array([[rows.loc[m, col] if m in rows.index else np.nan for col in cols] for m in mechs])
            image = ax.imshow(values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
            for i in range(len(mechs)):
                for j in range(4):
                    if not np.isnan(values[i, j]):
                        dark = values[i, j] > vmin + 0.6 * (vmax - vmin)
                        ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                color="#ffffff" if dark else "#222222")
            ax.set_xticks(range(4))
            ax.set_xticklabels(BLOOD_GROUPS, fontsize=8)
            ax.set_yticks(range(len(mechs)))
            ax.set_yticklabels([MECHANISMS[m][0] for m in mechs] if c == 0 else [], fontsize=8)
            ax.set_title(f"{SETTINGS[setting][0]}\neps = {eps:g}", fontsize=9)
            ax.tick_params(length=0)
    fig.colorbar(image, ax=axes, shrink=0.8, label="welfare of the unhealthy (mean utility)")
    save(fig, "compatibility_welfare_heatmap")


def groups_figure(s, eps):
    """Rows: wait and share transplanted, by blood group and by cPRA bin; columns: settings;
    one line per mechanism."""
    measures = [("wait_blood_{}", BLOOD_GROUPS, "wait (years), by blood group"),
                ("share_transplanted_blood_{}", BLOOD_GROUPS, "share transplanted, by blood group"),
                ("wait_cpra_{}", CPRA, "wait (years), by cPRA bin"),
                ("share_transplanted_cpra_{}", CPRA, "share transplanted, by cPRA bin")]
    fig, axes = plt.subplots(len(measures), 3, figsize=(11, 10), sharey="row")
    for r, (pattern, groups, label) in enumerate(measures):
        for c, setting in enumerate(SETTINGS):
            ax = axes[r][c]
            rows = s[(s["eps"] == eps) & (s["setting"] == setting)].set_index("mechanism")
            for m, (name, colour, marker) in MECHANISMS.items():
                if m in rows.index:
                    ax.plot(range(len(groups)), [rows.loc[m, pattern.format(g)] for g in groups], color=colour,
                            marker=marker, markersize=6, linewidth=2, label=name)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(groups)
            if r == 0:
                ax.set_title(SETTINGS[setting][0], fontsize=9)
            if groups is CPRA and r == len(measures) - 1:
                ax.set_xlabel("cPRA (%)", fontsize=8, color="#555555")
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
            style(ax)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, fontsize=8)
    fig.suptitle(f"eps = {eps:g}", y=0.955, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, f"compatibility_groups_eps{eps:g}")


def gap_figure(s):
    """O patients minus the others (welfare, wait, share transplanted), per mechanism: identical
    vs compatible (off as the reference), one row per eps."""
    eps_values = sorted(s["eps"].unique())
    measures = [("gap_O_welfare", "welfare gap (O - others)"), ("gap_O_wait", "wait gap (years, O - others)"),
                ("gap_O_share_transplanted", "share transplanted gap (O - others)")]
    mechs = [m for m in MECHANISMS if m in set(s["mechanism"])]
    fig, axes = plt.subplots(len(eps_values), 3, figsize=(12, 3.2 * len(eps_values)), squeeze=False)
    width = 0.8 / len(SETTINGS)
    for r, eps in enumerate(eps_values):
        for c, (measure, label) in enumerate(measures):
            ax = axes[r][c]
            for k, (setting, (name, colour, _)) in enumerate(SETTINGS.items()):
                rows = s[(s["eps"] == eps) & (s["setting"] == setting)].set_index("mechanism")
                values = [rows.loc[m, measure] if m in rows.index else np.nan for m in mechs]
                ax.bar(np.arange(len(mechs)) + (k - 1) * width, values, width * 0.9, color=colour, label=name)
            ax.axhline(0, color="#888888", linewidth=0.8)
            ax.set_xticks(range(len(mechs)))
            ax.set_xticklabels([MECHANISMS[m][0] for m in mechs], rotation=30, ha="right", fontsize=7)
            ax.set_title(f"{label}, eps = {eps:g}", fontsize=9)
            style(ax)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "compatibility_o_gap")


def print_summary(s):
    """The table behind the figures."""
    for eps in sorted(s["eps"].unique()):
        print(f"\n=== eps {eps:g} (mean over training seeds; unc = seeds ending uncongested) ===")
        print(f"{'mechanism':<16}{'setting':<12}{'seeds':>6}{'unc':>4}{'welfare h / u':>15}{'risky disc':>11}"
              f"{'offers/kid':>11}{'O->non-O':>9}{'gap O welf / wait / share':>28}   unhealthy welfare O A B AB")
        for m in MECHANISMS:
            for setting in SETTINGS:
                r = s[(s["eps"] == eps) & (s["mechanism"] == m) & (s["setting"] == setting)]
                if r.empty:
                    continue
                r = r.iloc[0]
                blood = " ".join(f"{r[f'welfare_unhealthy_blood_{g}']:.3f}" for g in BLOOD_GROUPS)
                print(f"{m:<16}{setting:<12}{r['seeds']:>6.0f}{r['uncongested']:>4.0f}{r['welfare_healthy']:>8.3f} / "
                      f"{r['welfare_unhealthy']:.3f}{100 * r['discard_risky']:>10.1f}%{r['offers_per_kidney_all']:>11.0f}"
                      f"{100 * r['o_kidneys_to_non_o']:>8.1f}%{r['gap_O_welfare']:>+10.3f} / {r['gap_O_wait']:+.2f} / "
                      f"{r['gap_O_share_transplanted']:+.3f}   {blood}")
    print("\nwelfare and wait by cPRA bin (" + ", ".join(CPRA) + "), FCFS:")
    for eps in sorted(s["eps"].unique()):
        for setting in SETTINGS:
            r = s[(s["eps"] == eps) & (s["mechanism"] == "fcfs") & (s["setting"] == setting)]
            if not r.empty:
                r = r.iloc[0]
                print(f"  eps {eps:g} {setting:<11} welfare " + " ".join(f"{r[f'welfare_cpra_{b}']:.3f}" for b in CPRA)
                      + "   wait " + " ".join(f"{r[f'wait_cpra_{b}']:.2f}" for b in CPRA))


if __name__ == "__main__":
    from kidneysim.config import load_config
    base = load_config()
    summary, cells = load()
    print(f"{len(cells)} cells: eps {sorted(cells['eps'].unique())}, mechanisms {sorted(cells['mechanism'].unique())}, "
          f"settings {sorted(cells['setting'].unique())}, training seeds {sorted(cells['train_seed'].unique())}")
    with recorded_output() as out:
        print_summary(summary)
    save_result("compatibility_summary", out.text(), script="compatibility", table=summary)
    matrix_figure(base.kidney_blood_groups, base.patient_blood_groups)
    heatmap_figure(summary)
    for eps in sorted(summary["eps"].unique()):
        groups_figure(summary, eps)
    gap_figure(summary)
