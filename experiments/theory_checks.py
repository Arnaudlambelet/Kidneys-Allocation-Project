"""Simulation against theory, with fixed rules or learned ones.

    python experiments/theory_checks.py --level 0           # AJQ, fixed strategies, ~8 min
    python experiments/theory_checks.py --level 0 --quick   # 2 scales x 3 seeds, ~1 min
    python experiments/theory_checks.py --level 1           # Segura's rule, ~2 min

Level 0: does the simulator converge to AJQ's fluid limit as the scale grows? Three fixed-strategy
scenarios on AJQ Example 1 (two types, FCFS): everyone accepts everything; unhealthy accept risky
kidneys, healthy only safe ones (equilibrium 1); everyone accepts only safe kidneys (equilibrium 2).
One table, simulation (mean +- half-width of the 95% CI over seeds) next to theory; also saved as
results/theory_checks/level0_table.md (for the report) and level0_table.csv (every value).
Level 1: Segura's Proposition 2 in the world with risky kidneys only (level1_risky_only.yaml),
for the threshold learner and qlearning: (a) sicker patients accept more declined kidneys; (b) nu
does not change the boundary; (c) where patients accept, next to theory.stopping_position.
The exact case of (c) (constant offer rate) is a test: tests/test_level1_validation.py.
The printed output is saved in results/theory_checks/ (output.save_result).
"""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import best_response
from kidneysim.training import train
from kidneysim.output import make_tables, recorded_output, save_result
from kidneysim.metrics import summarize, aggregate
from kidneysim.diagnostics import environment_batch, patients_per_bin, risky_boundary
from kidneysim.theory import level0_fluid_values, stopping_position

parser = argparse.ArgumentParser()
parser.add_argument("--level", type=int, choices=[0, 1], default=0)
parser.add_argument("--quick", action="store_true", help="level 0: 2 scales x 3 seeds")
args = parser.parse_args()
QUICK = args.quick
SCALES = [500, 2000] if QUICK else [500, 2000, 8000]   # patients per year
SEEDS = 3 if QUICK else 5
ENV_SEEDS = [2000, 2001, 2002, 2003]


HORIZON, WARMUP = 50, 25     # years


def set_scenario(p, name):
    p.policy = "safe_only" if name in ("eq1", "eq2") else "accept_all"
    p.patient_types[1].policy = "accept_all" if name == "eq1" else None


def measure(p, seed):
    """Every measure of one run (see kidneysim/metrics.py)."""
    inst = make_instance(p, seed)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p),
                   np.random.default_rng(seed), record_offers=False)
    return summarize(make_tables(raw, inst, p), p)


# what we show, in order: (scenario label, quantity label, [(scenario, quantity), ...])
ROWS = [
    ("Everyone accepts everything", "wait (years)", [("accept_all", "wait_safe")]),
    ("", "share transplanted, healthy", [("accept_all", "share_transplanted_healthy")]),
    ("", "share transplanted, unhealthy", [("accept_all", "share_transplanted_unhealthy")]),
    ("AJQ equilibrium 1", "T_safe", [("eq1", "wait_safe")]),
    ("", "T_risky", [("eq1", "wait_risky")]),
    ("", "risky kidneys discarded", [("eq1", "discard_risky")]),
    ("AJQ equilibrium 2", "T_safe", [("eq2", "wait_safe")]),
    ("", "risky kidneys discarded", [("eq2", "discard_risky")]),
    ("", "share transplanted (healthy / unhealthy)", [("eq2", "share_transplanted_healthy"), ("eq2", "share_transplanted_unhealthy")]),
]


def fmt(q, x, ci=None):
    """A value (and its 95% CI half-width if given), in % for discard shares."""
    if q.startswith("discard"):
        text = f"{100 * x:.1f}%".replace(".0%", "%")
        return text if ci is None else f"{text} ± {100 * ci:.1f}"
    return f"{x:.3f}" if ci is None else f"{x:.3f} ± {ci:.3f}"


def level0():
    th = level0_fluid_values(load_config("configs/level0.yaml"))
    results = {}   # (scenario, scale) -> aggregate() table: mean, ci95, n per measure
    for name in ["accept_all", "eq1", "eq2"]:
        for lam in SCALES:
            p = rescale(load_config("configs/level0.yaml"), lam)
            set_scenario(p, name)
            p.horizon, p.warmup = HORIZON, WARMUP
            t0 = time.time()
            runs = [measure(p, seed) for seed in range(SEEDS)]
            results[name, lam] = aggregate(runs)
            print(f"  {name:<10} {lam:>5} patients/year  done in {time.time() - t0:.0f}s")

    header = ["Scenario", "Quantity", "Theory"] + [f"{lam} / year" for lam in SCALES]
    table, csv_rows = [], []
    for group, label, items in ROWS:
        cells = [group, label, " / ".join(fmt(q, th[n][q]) for n, q in items)]
        for lam in SCALES:
            cells.append(" / ".join(fmt(q, results[n, lam].loc[q, "mean"], results[n, lam].loc[q, "ci95"])
                                    for n, q in items))
        table.append(cells)
    for (n, lam), agg in results.items():          # every measure, with theory where we have one
        for q, row in agg.iterrows():
            csv_rows.append({"scenario": n, "quantity": q, "scale": lam, "mean": row["mean"],
                             "ci95": row["ci95"], "theory": th[n].get(q, np.nan)})

    widths = [max(len(r[i]) for r in [header] + table) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) if i < 2 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(r, widths)))
    rule = "-" * len(line(header))
    print(f"\nLevel 0 (AJQ Example 1, FCFS, fixed strategies): simulation vs theory, "
          f"mean ± 95% CI over {SEEDS} seeds\n")
    print(line(header))
    for r in table:
        if r[0]:
            print(rule)
        print(line(r))
    print(rule)

    folder = Path("results") / "theory_checks"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(folder / "level0_table.csv", index=False)
    with open(folder / "level0_table.md", "w") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in table:
            f.write("| " + " | ".join(r) + " |\n")
    print(f"\nsaved {folder}/level0_table.md and {folder}/level0_table.csv")


def level1():
    print("=== Segura's Proposition 2, risky kidneys only (level1_risky_only.yaml) ===")
    worlds = {"(a) delta 0.3 vs 1.0, nu 0.6": [(0.3, 0.6), (1.0, 0.6)],
              "(b) nu 0.4 vs 0.8, delta 0.5": [(0.5, 0.4), (0.5, 0.8)]}
    for title, (a, b) in worlds.items():
        print(f"\n  {title}")
        for policy in ["learned", "qlearning"]:
            p = load_config("configs/level1_risky_only.yaml")
            p.policy = policy
            (p.patient_types[1].delta, p.patient_types[1].nu), (p.patient_types[2].delta,
                                                                p.patient_types[2].nu) = a, b
            mech, pols = make_mechanism(p), make_policies(p)
            train(p, mech, pols, rounds=20, per_round=2)
            batch = environment_batch(p, mech, pols, ENV_SEEDS)
            per_bin = patients_per_bin(batch, p)
            waits = [0.1, 0.2, 0.4, 0.6]
            for j in (1, 2):
                t = p.patient_types[j]
                pooled = best_response(batch, j, p, pooled=True)
                # Segura's deterministic path: a kidney reaching wait t was declined by the
                # patients ahead of t; Bellman accepts there once that number is <= its boundary
                ahead = np.cumsum(per_bin[::-1])[::-1][:40]
                accepts = np.flatnonzero(ahead <= risky_boundary(pooled, p, j, np.arange(40) * 0.05))
                where = (f"from wait {0.05 * accepts[0]:.2f}" if len(accepts) else
                         "never before 2 years (kidneys reach this type only when the list is shorter than usual)")
                rule = stopping_position(per_bin, 0.05, p.eta, t.delta, p.expiry_rounds)
                print(f"    {policy:<9} {t.name}: delta {t.delta}, nu {t.nu}: d-boundary at waits {waits}: "
                      f"learned {risky_boundary(pols[j], p, j, waits)}, pooled Bellman "
                      f"{risky_boundary(pooled, p, j, waits)}\n{'':<16}on the mean number of patients ahead, Bellman accepts "
                      f"{where}; Segura's position {rule:.2f}")
    print("\n  Segura's position assumes a deterministic list and an offer at every instant; here")
    print("  offers are random and discrete, kidneys only reach waits with fewer than eps patients")
    print("  ahead, and the density of the list jumps where a type leaves it.")


if __name__ == "__main__":
    with recorded_output() as out:
        level0() if args.level == 0 else level1()
    save_result(f"level{args.level}" + ("_quick" if QUICK and args.level == 0 else ""), out.text())
