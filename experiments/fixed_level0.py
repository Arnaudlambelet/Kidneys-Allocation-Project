"""Level 0 with fixed strategies: does the simulator converge to the theory as the scale grows?
(Patients do not learn here; for learning patients see learn_level0.py.)

    python experiments/fixed_level0.py           # full run, ~8 min
    python experiments/fixed_level0.py --quick   # 2 scales x 3 seeds, ~1 min

Prints one table comparing simulation (mean ± half-width of the 95% CI over seeds)
and theory, and saves it to results/:
  fixed_level0.md    the same table, ready to paste in the report
  fixed_level0.csv   every value, for further analysis

Three fixed-strategy scenarios on AJQ Example 1 (two types, FCFS):
  accept_all : everyone accepts everything
  eq1        : unhealthy accept risky kidneys, healthy only safe ones (AJQ equilibrium 1)
  eq2        : everyone accepts only safe kidneys                    (AJQ equilibrium 2)
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, ".")
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.output import make_tables
from kidneysim.metrics import summarize, aggregate

QUICK = "--quick" in sys.argv
SCALES = [500, 2000] if QUICK else [500, 2000, 8000]   # patients per year
SEEDS = 3 if QUICK else 5
HORIZON, WARMUP = 50, 25     # years


def theory(p):
    """Fluid-limit values (large scale) for the three scenarios."""
    h, u = p.patient_types
    s = p.lambda_s / p.lambda_p
    r = p.lambda_r / p.lambda_p

    def wait_where_supply_runs_out(supply):
        # FCFS, everyone accepts: survivors at the front = kidneys available
        return brentq(lambda T: h.share * np.exp(-h.delta * T)
                      + u.share * np.exp(-u.delta * T) - supply, 0, 100)

    T_all = wait_where_supply_runs_out(s + r)
    T_safe_only = wait_where_supply_runs_out(s)
    # eq1: risky kidneys feed the unhealthy, safe kidneys feed the healthy
    T_r = np.log(u.share / r) / u.delta
    T_s = np.log(h.share / s) / h.delta

    # keys are measure names from kidneysim/metrics.py
    def values(T_safe, T_risky, discard, T_healthy, T_unhealthy):
        return {"wait_safe": T_safe, "wait_risky": T_risky, "discard_risky": discard,
                "share_transplanted_healthy": np.exp(-h.delta * T_healthy),
                "share_transplanted_unhealthy": np.exp(-u.delta * T_unhealthy)}

    return {
        "accept_all": values(T_all, T_all, 0.0, T_all, T_all),
        "eq1": values(T_s, T_r, 0.0, T_s, T_r),
        "eq2": values(T_safe_only, np.nan, 1.0, T_safe_only, T_safe_only),
    }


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


def main():
    th = theory(load_config("configs/level0.yaml"))
    results = {}   # (scenario, scale) -> aggregate() table: mean, ci95, n per measure
    for name in ["accept_all", "eq1", "eq2"]:
        for lam in SCALES:
            p = load_config("configs/level0.yaml")
            set_scenario(p, name)
            p.horizon, p.warmup = HORIZON, WARMUP
            p.lambda_p, p.lambda_s, p.lambda_r = lam, 0.4 * lam, 0.4 * lam
            p.expiry_rounds = round(0.46 * lam)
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

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(csv_rows).to_csv("results/fixed_level0.csv", index=False)
    with open("results/fixed_level0.md", "w") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in table:
            f.write("| " + " | ".join(r) + " |\n")
    print("\nsaved results/fixed_level0.md and results/fixed_level0.csv")


if __name__ == "__main__":
    main()
