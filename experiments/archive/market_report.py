"""Figures and report of the market-composition study (cells of experiments/scenarios.py in results/market/).

    python experiments/market_report.py                      # from the folder that holds results/market/
    python experiments/market_report.py --root ../kidneysim-market/results/market

Blocks: M1 (6 mechanisms x 25 compositions x eps 0.1 / 0.46), M2 (FCFS, threshold with 5% explorers: the
equilibrium FCFS reference), M3 (scarcity: s + r 0.5 and 1.2 at eps 0.1, 4 mechanisms). A composition =
(share of risky kidneys r / (s + r), share of unhealthy patients). Each number is the mean over the training
seeds of a setting; each cell of a seed is already a mean over the 5 evaluation worlds (seeds 0-4).
Figures (PNG and PDF) in the root folder, x axis = risky share, y axis = unhealthy share; REPORT.md there.
"""
import argparse
import glob
import subprocess
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

MECH = {"fcfs": "FCFS", "batch10": "batch k = 10", "oracle": "oracle screening", "pi": "AJQ's Pi",
        "fcfs_random_0": "random order", "fcfs_first_10": "FCFS first 10, then random"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("diff", ["#257de0", "#f0f0f0", "#f47230"])
KEYS = ["block", "mechanism", "eps", "sr", "risky_share", "unhealthy_share"]
LONG_SAFE_WAIT = 8.0       # years: beyond this the 25-year horizon after warm-up may censor patients


def load(root):
    """Every saved cell of M1, M2, M3, with a block column."""
    parts = []
    for block in ("M1", "M2", "M3"):
        files = [f for f in glob.glob(str(root / block / "*.csv")) if not Path(f).stem.startswith("summary")]
        if files:
            parts.append(pd.concat([pd.read_csv(f) for f in files], ignore_index=True).assign(block=block))
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(t):
        t["congested"] = (t["regime"] == "congested").astype(float)
        t["bistable"] = (t["regime"] == "bistable").astype(float)
        # a seed's small-group gain counts as significant when its 95% CI excludes 0 on the positive side
        t["gain_significant"] = (t["group_pooled_unhealthy"] - t["group_pooled_unhealthy_ci95"] > 0).astype(float)
    return t


def by_setting(t):
    """Mean over training seeds of every setting."""
    g = t.groupby(KEYS)
    return g.agg(seeds=("train_seed", "nunique"), converged=("converged", "mean"),
                 congested=("congested", "mean"), bistable=("bistable", "mean"),
                 welfare_healthy=("welfare_healthy", "mean"), welfare_unhealthy=("welfare_unhealthy", "mean"),
                 welfare_all=("welfare_all", "mean"), discard_risky=("discard_risky", "mean"),
                 wait_safe=("wait_safe", "mean"), rank=("recipient_rank_mean", "mean"),
                 share_lottery=("share_lottery", "mean"), cit=("cit_transplanted_mean", "mean"),
                 gain=("group_pooled_unhealthy", "mean"), gain_ci=("group_pooled_unhealthy_ci95", "mean"),
                 gain_significant=("gain_significant", "mean"), seconds=("seconds", "mean")).reset_index()


def grid(s, value):
    """5 x 5 array: rows = unhealthy share (ascending), columns = risky share (ascending)."""
    table = s.pivot_table(index="unhealthy_share", columns="risky_share", values=value)
    return table.sort_index().sort_index(axis=1)


def heatmap_figure(panels, value, title, name, root, diverging=False, fmt="{:.2f}", mark=None, vmin=None, vmax=None):
    """panels: list of rows, each a list of (subtitle, setting table); one heatmap per panel."""
    n_rows, n_cols = len(panels), max(len(r) for r in panels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.5 * n_rows + 0.6), squeeze=False)
    values = np.concatenate([grid(s, value).values.ravel() for row in panels for _, s in row]) if panels else np.array([0])
    if diverging:
        lim = max(0.01, float(np.nanmax(np.abs(values))))
        norm, cmap = TwoSlopeNorm(0, -lim, lim), DIVERGING
    else:
        norm = plt.Normalize(np.nanmin(values) if vmin is None else vmin, np.nanmax(values) if vmax is None else vmax)
        cmap = SEQUENTIAL
    for i, row in enumerate(panels):
        for j in range(n_cols):
            ax = axes[i, j]
            if j >= len(row):
                ax.axis("off")
                continue
            subtitle, s = row[j]
            g = grid(s, value)
            ax.imshow(g.values, cmap=cmap, norm=norm, origin="lower", aspect="auto")
            flags = grid(s, mark).values if mark else None
            for a in range(g.shape[0]):
                for b in range(g.shape[1]):
                    v = g.values[a, b]
                    if np.isnan(v):
                        continue
                    text = fmt.format(v) + ("*" if flags is not None and flags[a, b] >= 0.5 else "")
                    dark = (not diverging) and norm(v) > 0.6
                    ax.text(b, a, text, ha="center", va="center", fontsize=6.5, color="white" if dark else "#222222")
            ax.set_xticks(range(g.shape[1]))
            ax.set_xticklabels([f"{x:g}" for x in g.columns], fontsize=7)
            ax.set_yticks(range(g.shape[0]))
            ax.set_yticklabels([f"{x:g}" for x in g.index], fontsize=7)
            ax.set_title(subtitle, fontsize=8)
            if i == n_rows - 1:
                ax.set_xlabel("risky share r / (s + r)", fontsize=7)
            if j == 0:
                ax.set_ylabel("unhealthy share", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"{name}.{suffix}", dpi=170)
    plt.close(fig)
    return f"{name}.png"


def m1_panels(s, mechs=MECH):
    """Rows = eps, columns = mechanisms."""
    m1 = s[s["block"] == "M1"]
    return [[(f"{MECH[m]}, eps {e:g}", m1[(m1["eps"] == e) & (m1["mechanism"] == m)]) for m in mechs
             if ((m1["eps"] == e) & (m1["mechanism"] == m)).any()] for e in sorted(m1["eps"].unique())]


def markdown(table, columns):
    head = "| " + " | ".join(name for name, _ in columns) + " |"
    lines = [head, "|" + "---|" * len(columns)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join(f(r) for _, f in columns) + " |")
    return "\n".join(lines)


def composition_list(s):
    return ", ".join(f"({r:g}, {u:g})" for r, u in zip(s["risky_share"], s["unhealthy_share"])) or "none"


def findings(s):
    """Statements computed from the numbers only."""
    out = []
    m1, m2, m3 = (s[s["block"] == b] for b in ("M1", "M2", "M3"))
    for e in sorted(m1["eps"].unique()):
        f = m1[(m1["mechanism"] == "fcfs") & (m1["eps"] == e)]
        cong = f[f["congested"] >= 0.5]
        out.append(f"- **FCFS congests** (threshold learner, at least 2 of 3 seeds congested) at eps {e:g} in "
                   f"{len(cong)} of {len(f)} compositions (risky share, unhealthy share): {composition_list(cong)}.")
        ref = m2[m2["eps"] == e]
        if len(ref):
            cong2 = ref[ref["congested"] >= 0.5]
            out.append(f"  With 5% explorers (M2, the equilibrium reference) FCFS congests in {len(cong2)} of {len(ref)}: "
                       f"{composition_list(cong2)}.")
        here = m1[m1["eps"] == e]
        best = here.loc[here.groupby(["risky_share", "unhealthy_share"])["welfare_all"].idxmax()]
        counts = best["mechanism"].value_counts()
        out.append(f"- **Best mean welfare** at eps {e:g}, compositions won per mechanism: "
                   + ", ".join(f"{m} {n}" for m, n in counts.items()) + ".")
        if len(ref):
            merged = here.merge(ref[["risky_share", "unhealthy_share", "welfare_all", "welfare_unhealthy"]],
                                on=["risky_share", "unhealthy_share"], suffixes=("", "_ref"))
            merged["gain_all"] = merged["welfare_all"] - merged["welfare_all_ref"]
            top = merged.loc[merged["gain_all"].idxmax()]
            out.append(f"  Largest gain in mean welfare over FCFS with explorers: {top['mechanism']} at composition "
                       f"({top['risky_share']:g}, {top['unhealthy_share']:g}), {top['gain_all']:+.3f} "
                       f"({top['welfare_all_ref']:.3f} -> {top['welfare_all']:.3f}).")
        sig = here[here["gain_significant"] >= 0.5]
        per = sig["mechanism"].value_counts()
        out.append(f"- **Not an equilibrium** (unhealthy small-group gain significant in at least 2 of 3 seeds) at eps {e:g}: "
                   + (", ".join(f"{m} in {n} compositions" for m, n in per.items()) if len(per) else "no setting") + ".")
    if len(m3):
        for sr in sorted(m3["sr"].unique()):
            f = m3[(m3["sr"] == sr) & (m3["mechanism"] == "fcfs")]
            base = m1[(m1["eps"] == 0.1) & (m1["mechanism"] == "fcfs")]
            out.append(f"- **Scarcity**: FCFS congests in {int((f['congested'] >= 0.5).sum())} of {len(f)} compositions at "
                       f"s + r {sr:g} (eps 0.1), against {int((base['congested'] >= 0.5).sum())} of {len(base)} at s + r 0.8.")
            for m in [m for m in MECH if m != "fcfs" and m in set(m3["mechanism"])]:
                g = m3[(m3["sr"] == sr) & (m3["mechanism"] == m)]
                out.append(f"  {m}: congested in {int((g['congested'] >= 0.5).sum())} of {len(g)}, mean unhealthy welfare "
                           f"{g['welfare_unhealthy'].mean():.3f} (FCFS {f['welfare_unhealthy'].mean():.3f}).")
    for e in sorted(m1["eps"].unique()):
        here = m1[m1["eps"] == e].groupby("mechanism")[["welfare_all", "welfare_unhealthy", "welfare_healthy", "rank",
                                                         "discard_risky"]].mean()
        out.append(f"- **Efficiency / equity / seniority** at eps {e:g} (means over the 25 compositions): "
                   + "; ".join(f"{m}: mean welfare {r['welfare_all']:.3f}, healthy {r['welfare_healthy']:.3f}, unhealthy "
                               f"{r['welfare_unhealthy']:.3f}, recipient rank {r['rank']:.1f}, risky discarded "
                               f"{100 * r['discard_risky']:.0f}%" for m, r in here.iterrows()) + ".")
    return out


def main(root):
    t = load(root)
    if t.empty:
        print(f"no cells in {root}")
        return
    s = by_setting(t)
    figures = []
    measures = [("welfare_unhealthy", "unhealthy welfare", {}), ("welfare_healthy", "healthy welfare", {}),
                ("welfare_all", "mean welfare (all settled patients)", {}),
                ("discard_risky", "share of risky kidneys discarded", {"vmin": 0, "vmax": 1}),
                ("congested", "regime: share of training seeds congested", {"vmin": 0, "vmax": 1}),
                ("rank", "recipient rank (patients who arrived earlier and were still waiting)", {"fmt": "{:.0f}"})]
    for value, label, extra in measures:
        figures.append((label, heatmap_figure(m1_panels(s), value, f"M1, threshold learner: {label}", f"m1_{value}", root, **extra)))
    figures.append(("unhealthy small-group gain (* = significant in at least 2 of 3 seeds)",
                    heatmap_figure(m1_panels(s), "gain", "M1: unhealthy small-group gain on the pooled best response "
                                   "(* = significant in at least 2 of 3 seeds; positive = not an equilibrium)", "m1_gain", root,
                                   diverging=True, fmt="{:+.3f}", mark="gain_significant")))
    ref = s[s["block"] == "M2"]
    if len(ref):
        diff = s[s["block"] == "M1"].merge(ref[["eps", "risky_share", "unhealthy_share", "welfare_all", "welfare_unhealthy"]],
                                           on=["eps", "risky_share", "unhealthy_share"], suffixes=("", "_ref"))
        for value in ("welfare_unhealthy", "welfare_all"):
            diff[f"{value}_diff"] = diff[value] - diff[f"{value}_ref"]
            figures.append((f"{value} minus FCFS with explorers",
                            heatmap_figure(m1_panels(diff), f"{value}_diff", f"M1 minus M2 (FCFS, threshold with 5% "
                                           f"explorers): {value.replace('_', ' ')}", f"diff_{value}", root, diverging=True,
                                           fmt="{:+.3f}")))
        figures.append(("M2 reference", heatmap_figure([[(f"FCFS + explorers, eps {e:g}", ref[ref["eps"] == e])
                                                         for e in sorted(ref["eps"].unique())]], "welfare_unhealthy",
                                                       "M2 (FCFS, 5% explorers): unhealthy welfare", "m2_welfare_unhealthy", root)))
    m3 = s[s["block"] == "M3"]
    if len(m3):
        for value, label, extra in [("welfare_unhealthy", "unhealthy welfare", {}),
                                    ("congested", "share of seeds congested", {"vmin": 0, "vmax": 1})]:
            panels = [[(f"{MECH[m]}, s + r {sr:g}", m3[(m3["sr"] == sr) & (m3["mechanism"] == m)])
                       for m in MECH if ((m3["sr"] == sr) & (m3["mechanism"] == m)).any()] for sr in sorted(m3["sr"].unique())]
            figures.append((f"M3 {label}", heatmap_figure(panels, value, f"M3 (eps 0.1): {label}", f"m3_{value}", root, **extra)))

    def git(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):          # Git not installed
            return ""
    progress = (root / "progress.txt").read_text() if (root / "progress.txt").exists() else ""
    failed = [l for l in progress.splitlines() if l.startswith("FAILED")]
    long_wait = s[s["wait_safe"] > LONG_SAFE_WAIT]
    lines = [f"# Market composition study\n",
             f"Written {datetime.now():%Y-%m-%d %H:%M} from {len(t)} cells ({len(s)} settings); code commit "
             f"{git('rev-parse', '--short', 'HEAD')}. Threshold learner, start accept, 3 training seeds, 5 evaluation "
             "worlds, eta_paper 1, level 1 otherwise. Composition = (risky share r / (s + r), unhealthy share). Numbers "
             "are means over seeds. Congested = more than half the risky kidneys discarded in every evaluation world.\n",
             "## Findings (from the numbers below)\n", *findings(s), "\n## Figures\n"]
    lines += [f"### {label}\n![{label}]({path})\n" for label, path in figures]
    lines += ["## Anomalies\n",
              f"- Failed cells: {len(failed)}" + ("".join(f"\n  - {l}" for l in failed) if failed else "."),
              f"- Settings where not every seed converged within 30 rounds: {int((s['converged'] < 1).sum())} of {len(s)}.",
              f"- Bistable settings (some evaluation worlds congested, others not, in at least one seed): "
              f"{int((s['bistable'] > 0).sum())}.",
              f"- Settings with a mean wait for a safe kidney above {LONG_SAFE_WAIT:g} years ({len(long_wait)}): the 25 measured "
              "years may censor patients there (a settled patient still waiting at the horizon counts as utility 0), so "
              "their welfare is a lower bound: " + composition_list(long_wait.drop_duplicates(["risky_share", "unhealthy_share"])) + ".",
              "\n## Tables (mean over seeds)\n"]
    columns = [("block", lambda r: r["block"]), ("mechanism", lambda r: r["mechanism"]), ("eps", lambda r: f"{r['eps']:g}"),
               ("s + r", lambda r: f"{r['sr']:g}"), ("risky", lambda r: f"{r['risky_share']:g}"),
               ("unhealthy", lambda r: f"{r['unhealthy_share']:g}"), ("congested", lambda r: f"{r['congested']:.2f}"),
               ("welfare h / u / all", lambda r: f"{r['welfare_healthy']:.3f} / {r['welfare_unhealthy']:.3f} / {r['welfare_all']:.3f}"),
               ("risky disc.", lambda r: f"{100 * r['discard_risky']:.0f}%"), ("T_safe", lambda r: f"{r['wait_safe']:.2f}"),
               ("rank", lambda r: f"{r['rank']:.0f}"), ("lottery", lambda r: "" if np.isnan(r["share_lottery"]) else f"{r['share_lottery']:.2f}"),
               ("small group u", lambda r: f"{r['gain']:+.3f} ({r['gain_ci']:.3f})"), ("conv.", lambda r: f"{r['converged']:.2f}")]
    for block in ("M1", "M2", "M3"):
        part = s[s["block"] == block].sort_values(["eps", "sr", "mechanism", "risky_share", "unhealthy_share"])
        if len(part):
            lines += [f"\n### {block}\n", markdown(part, columns)]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    s.to_csv(root / "market_by_setting.csv", index=False)
    print(f"wrote {root / 'REPORT.md'} and {len(figures)} figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/market")
    main(Path(parser.parse_args().root))
