"""Level 0: does the simulator converge to the theory as the scale grows?

    python experiments/convergence_level0.py           # full run, ~8 min
    python experiments/convergence_level0.py --quick   # 2 scales x 3 seeds, ~1 min

Prints one table comparing simulation and theory, and saves it to results/:
  convergence_level0.md    the same table, ready to paste in the report
  convergence_level0.csv   every value, for further analysis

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
from kidneysim.engine import simulate, KIDNEY_TRANSPLANTED, EXPIRED, TRANSPLANTED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies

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
    return {
        "accept_all": {"T_safe": T_all, "T_risky": T_all, "discard": 0.0,
                       "tr_healthy": np.exp(-h.delta * T_all), "tr_unhealthy": np.exp(-u.delta * T_all)},
        "eq1": {"T_safe": T_s, "T_risky": T_r, "discard": 0.0,
                "tr_healthy": np.exp(-h.delta * T_s), "tr_unhealthy": np.exp(-u.delta * T_r)},
        "eq2": {"T_safe": T_safe_only, "T_risky": np.nan, "discard": 1.0,
                "tr_healthy": np.exp(-h.delta * T_safe_only), "tr_unhealthy": np.exp(-u.delta * T_safe_only)},
    }


def set_scenario(p, name):
    p.policy = "safe_only" if name in ("eq1", "eq2") else "accept_all"
    p.patient_types[1].policy = "accept_all" if name == "eq1" else None


def measure(p, seed):
    inst = make_instance(p, seed)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p),
                   np.random.default_rng(seed), record_offers=False)
    k, pat = raw["kidneys"], raw["patients"]
    late = inst.k_arrival > p.warmup
    used = late & (k["outcome"] == KIDNEY_TRANSPLANTED)
    wait = np.full(len(k["outcome"]), np.nan)
    wait[used] = inst.k_arrival[used] - inst.p_arrival[k["recipient"][used]]
    # patients whose fate is settled long before the end
    settled = (inst.p_arrival > p.warmup) & (inst.p_arrival < p.horizon - 10)
    tr = pat["status"] == TRANSPLANTED
    out = {
        "T_safe": np.nanmean(wait[~inst.k_risky]),
        "T_risky": np.nanmean(wait[inst.k_risky]) if (used & inst.k_risky).any() else np.nan,
        "discard": (k["outcome"][late & inst.k_risky] == EXPIRED).mean(),
    }
    for j, name in enumerate(["healthy", "unhealthy"]):
        out[f"tr_{name}"] = tr[settled & (inst.p_type == j)].mean()
    return out


# what we show, in order: (scenario label, quantity label, [(scenario, quantity), ...])
ROWS = [
    ("Everyone accepts everything", "wait (years)", [("accept_all", "T_safe")]),
    ("", "share transplanted, healthy", [("accept_all", "tr_healthy")]),
    ("", "share transplanted, unhealthy", [("accept_all", "tr_unhealthy")]),
    ("AJQ equilibrium 1", "T_safe", [("eq1", "T_safe")]),
    ("", "T_risky", [("eq1", "T_risky")]),
    ("", "risky kidneys discarded", [("eq1", "discard")]),
    ("AJQ equilibrium 2", "T_safe", [("eq2", "T_safe")]),
    ("", "risky kidneys discarded", [("eq2", "discard")]),
    ("", "share transplanted (healthy / unhealthy)", [("eq2", "tr_healthy"), ("eq2", "tr_unhealthy")]),
]


def fmt(q, x):
    if q == "discard":
        return f"{100 * x:.1f}%".replace(".0%", "%")
    return f"{x:.3f}"


def main():
    th = theory(load_config("configs/level0.yaml"))
    results = {}   # (scenario, quantity, scale) -> (mean, ci)
    for name in ["accept_all", "eq1", "eq2"]:
        for lam in SCALES:
            p = load_config("configs/level0.yaml")
            set_scenario(p, name)
            p.horizon, p.warmup = HORIZON, WARMUP
            p.lambda_p, p.lambda_s, p.lambda_r = lam, 0.4 * lam, 0.4 * lam
            p.expiry_rounds = round(0.46 * lam)
            t0 = time.time()
            runs = [measure(p, seed) for seed in range(SEEDS)]
            for q in runs[0]:
                v = np.array([r[q] for r in runs])
                if np.isnan(v).all():      # e.g. T_risky when nobody accepts risky kidneys
                    results[name, q, lam] = (np.nan, np.nan)
                else:
                    results[name, q, lam] = (np.nanmean(v), 1.96 * np.nanstd(v) / np.sqrt(SEEDS))
            print(f"  {name:<10} {lam:>5} patients/year  done in {time.time() - t0:.0f}s")

    header = ["Scenario", "Quantity", "Theory"] + [f"{lam} / year" for lam in SCALES]
    table, csv_rows = [], []
    for group, label, items in ROWS:
        cells = [group, label, " / ".join(fmt(q, th[n][q]) for n, q in items)]
        for lam in SCALES:
            cells.append(" / ".join(fmt(q, results[n, q, lam][0]) for n, q in items))
        table.append(cells)
    for (n, q, lam), (mean, ci) in results.items():
        csv_rows.append({"scenario": n, "quantity": q, "scale": lam,
                         "mean": mean, "ci95": ci, "theory": th[n][q]})

    widths = [max(len(r[i]) for r in [header] + table) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) if i < 2 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(r, widths)))
    rule = "-" * len(line(header))
    print(f"\nLevel 0 (AJQ Example 1, FCFS): simulation vs theory, mean over {SEEDS} seeds\n")
    print(line(header))
    for r in table:
        if r[0]:
            print(rule)
        print(line(r))
    print(rule)

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(csv_rows).to_csv("results/convergence_level0.csv", index=False)
    with open("results/convergence_level0.md", "w") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in table:
            f.write("| " + " | ".join(r) + " |\n")
    print("\nsaved results/convergence_level0.md and results/convergence_level0.csv")


if __name__ == "__main__":
    main()
