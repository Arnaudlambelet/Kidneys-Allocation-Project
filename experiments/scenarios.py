"""Scenario grid at level 1: expiry (CIT limit) x deterioration x mechanism, threshold learner.

    python experiments/scenarios.py --cit-max 24 --eta-paper 1 --mechanism batch10   # one cell
    python experiments/scenarios.py --summary                                         # merge every cell

Every cell is written in hours of cold ischemia (step 10d): CIT = t0 + c * d with t0 = 10 h and
c = 0.5 h per round (base.yaml, both placeholders). A kidney expires once its CIT would exceed
--cit-max: 24 h and 36 h (viability limits cited by Segura), or 125 h = 10 + 0.5 * 230, the CIT
equivalent of AJQ's epsilon = 0.46 at 500 patients/year with one offer per round. Quality is lost per
hour: eta_paper / lambda_p per round of 0.5 h, i.e. 2 * eta_paper / lambda_p per hour (eta_paper = 1 is
level1.yaml's 0.002 per round). Mechanisms: fcfs, batch10 (10 patients per round, a round lasts 0.5 h
like one offer), batch10_2h (same, but a round lasts 2 h: fewer rounds before expiry and 4 times the
quality loss per round), oracle, pi, fcfs_random_0 and fcfs_random_0.1 (FCFS for a share f of the
offer budget, then random order).

One start (accept every risky kidney), no explorers, 5 evaluation worlds. Light certification: the
outcomes, the regime per world, and per type the gain of a 3% group playing the pooled Bellman best
response (own offers where the order depends on the type; two states under Pi). The learned
acceptance boundary is the CIT (hours) of the most declined kidney accepted at a few waits.
Each cell is saved in results/scenarios/<cell>.txt and .csv; --summary merges the cells into
results/scenarios/scenarios_summary.txt and .csv.
"""
import argparse
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
sys.path.insert(0, ".")
from kidneysim.config import load_config
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train
from kidneysim.output import recorded_output, save_result
from kidneysim.metrics import aggregate
from kidneysim.training import evaluate
from kidneysim.diagnostics import (environment_batch, small_group_deviation, probe_grid,
                                   acceptance_boundary)
from kidneysim.policies.bellman import best_response

# name -> (registry name, parameters, hours per round of this mechanism or None for the default c)
MECHANISMS = {"fcfs": ("fcfs", {}, None), "batch10": ("batch", {"batch_size": 10}, None),
              "batch10_2h": ("batch", {"batch_size": 10}, 2.0), "oracle": ("oracle", {}, None),
              "pi": ("pi", {}, None), "fcfs_random_0": ("fcfs_then_random", {"fcfs_share": 0.0}, None),
              "fcfs_random_0.1": ("fcfs_then_random", {"fcfs_share": 0.1}, None)}
WAITS = [0.0, 0.4, 0.8, 1.2, 1.6]     # waits (years) where the acceptance boundary is printed
ENV_SEEDS = [2000, 2001, 2002, 2003]
EVAL_SEEDS = list(range(5))

parser = argparse.ArgumentParser()
parser.add_argument("--cit-max", type=float, default=125.0, help="hours (125 = epsilon 0.46)")
parser.add_argument("--eta-paper", type=float, default=1.0, help="quality lost per mass 1 of declines")
parser.add_argument("--mechanism", choices=list(MECHANISMS), default="fcfs")
parser.add_argument("--summary", action="store_true", help="merge the saved cells")
args = parser.parse_args()
CELL = f"cit{args.cit_max:g}_eta{args.eta_paper:g}_{args.mechanism}"


def make_params():
    """level1.yaml with expiry and deterioration written in hours, for this cell's mechanism.
    The YAML is saved next to the results, then read by load_config (which converts the hours)."""
    base = load_config("configs/level1.yaml")
    with open("configs/level1.yaml") as f:
        level = yaml.safe_load(f)
    level.pop("eta")       # given per hour below instead
    name, settings, hours_per_round = MECHANISMS[args.mechanism]
    level.update(settings)
    level.update({"mechanism": name, "cit_max": args.cit_max,
                  "quality_loss_per_hour": args.eta_paper / base.lambda_p / base.cit_per_round})
    if hours_per_round is not None:
        level["cit_per_round_by_mechanism"] = {name: hours_per_round}
    path = Path("results") / "scenarios" / "configs" / f"{CELL}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(level, sort_keys=False))
    p = load_config(str(path))
    p.policy, p.explorers = "learned", 0.0
    return p


def boundary_hours(policy, p, j):
    """CIT (hours) of the most declined safe and risky kidney the policy accepts at WAITS
    (NaN: refuses even a fresh one)."""
    grid = probe_grid(p, j, waits=np.array(WAITS) + 0.025, d=np.arange(0, p.expiry_rounds + 1))
    table = acceptance_boundary(policy, grid)
    hours = lambda d: [p.cit_base + p.cit_per_round * x if x >= 0 else np.nan for x in d]
    return hours(table["safe"].values), hours(table["risky"].values)


def run_cell():
    p = make_params()
    mech, pols = make_mechanism(p), make_policies(p)
    print(f"cell {CELL}: mechanism {p.mechanism}, batch size {mech.batch_size}, {p.cit_per_round:g} h per round, "
          f"expiry after {p.expiry_rounds} rounds (CIT {p.cit_base + p.cit_per_round * p.expiry_rounds:g} h), "
          f"eta {p.eta:.5f} per round, {p.lambda_p:g} patients/year")
    history = train(p, mech, pols, rounds=30, per_round=2)
    converged = len(history) < 30
    print(f"threshold learner, start accept: {'stopped after' if converged else 'did not converge within'} "
          f"{len(history)} rounds")
    summaries = evaluate(p, mech, pols, EVAL_SEEDS)
    o = aggregate(summaries)["mean"].to_dict()
    discards = [run["discard_risky"] for run in summaries]
    congested = np.array(discards) > 0.5
    regime = "congested" if congested.all() else ("bistable" if congested.any() else "uncongested")
    print(f"regime {regime} (risky discarded per world: {', '.join(f'{x:.2f}' for x in discards)})")
    print(f"CIT of transplanted kidneys: mean {o['cit_transplanted_mean']:.1f} h, median "
          f"{o['cit_transplanted_median']:.1f} h, 90th percentile {o['cit_transplanted_q90']:.1f} h")
    print(f"T_safe {o['wait_safe']:.3f}  T_risky {o['wait_risky']:.3f}  risky discarded "
          f"{100 * o['discard_risky']:.1f}%  all discarded {100 * o['discard_all']:.1f}%  kappa of risky "
          f"{o['kappa_risky']:.3f}  welfare healthy {o['welfare_healthy']:.3f}, unhealthy {o['welfare_unhealthy']:.3f}")

    row = {"cell": CELL, "cit_max": args.cit_max, "eta_paper": args.eta_paper, "mechanism": args.mechanism,
           "hours_per_round": p.cit_per_round, "expiry_rounds": p.expiry_rounds, "eta_per_round": p.eta,
           "rounds": len(history), "converged": converged, "regime": regime,
           "discards_per_world": " ".join(f"{x:.2f}" for x in discards)}
    row.update({k: v for k, v in o.items() if k.startswith(("cit_", "wait_", "discard_", "kappa_", "welfare_",
                                                             "share_transplanted_", "risky_to_"))})
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    print(f"{'type':<10}{'small group, pooled BR':>24}   CIT boundary at waits {WAITS} (h; - = refuses a fresh one)")
    for j, t in enumerate(p.patient_types):
        pooled = best_response(batch, j, p, pooled=mech.type_blind, two_states=mech.excludes_risky_decliners)
        g = small_group_deviation(p, mech, pols, j, pooled, EVAL_SEEDS)
        safe, risky = boundary_hours(pols[j], p, j)
        text = lambda hours: "[" + ", ".join("-" if np.isnan(h) else f"{h:g}" for h in hours) + "]"
        print(f"{t.name:<10}{g['mean']:>+15.4f} +- {g['ci95']:.4f}   safe {text(safe)}  risky {text(risky)}")
        row.update({f"group_pooled_{t.name}": g["mean"], f"group_pooled_{t.name}_ci95": g["ci95"]})
        for w, s, r in zip(WAITS, safe, risky):
            row[f"boundary_safe_{t.name}_{w:g}"], row[f"boundary_risky_{t.name}_{w:g}"] = s, r
    return row


def summary():
    """Merge the saved cells into one table."""
    files = sorted(f for f in glob.glob("results/scenarios/cit*.csv"))
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    order = {m: i for i, m in enumerate(MECHANISMS)}
    t = t.sort_values(["cit_max", "eta_paper", "mechanism"], key=lambda c: c.map(order) if c.name == "mechanism"
                      else c).reset_index(drop=True)
    print(f"Scenario grid: {len(t)} cells. Placeholders: t0 = 10 h, c = 0.5 h per round (2 h for batch10_2h); "
          f"CIT limit 125 h = epsilon 0.46. Threshold learner, start accept, 5 evaluation worlds.")
    print("CIT: transplanted kidneys (mean / median / 90th percentile, hours). small group: gain of a 3% group on the "
          "pooled best response, healthy / unhealthy (95% CI half-width of the unhealthy). boundary: CIT (h) of the most "
          f"declined risky kidney the unhealthy accept at waits {WAITS} (- = refuse even a fresh one); healthy "
          "boundaries are in the CSV.")
    print(f"\n{'CIT max':>7}{'eta':>5}  {'mechanism':<16}{'rnds':>5} {'regime':<12}{'CIT mean/med/q90':>18}"
          f"{'T_safe':>7}{'T_risky':>8}{'risky disc':>11}{'welfare':>15}{'small group':>22}  unhealthy boundary")
    for _, r in t.iterrows():
        rounds = f"{r['rounds']}{'' if r['converged'] else '+'}"
        cit = f"{r['cit_transplanted_mean']:.0f}/{r['cit_transplanted_median']:.0f}/{r['cit_transplanted_q90']:.0f}"
        bound = " ".join("-" if np.isnan(r[f"boundary_risky_unhealthy_{w:g}"]) else
                         f"{r[f'boundary_risky_unhealthy_{w:g}']:.0f}" for w in WAITS)
        print(f"{r['cit_max']:>7g}{r['eta_paper']:>5g}  {r['mechanism']:<16}{rounds:>5} {r['regime']:<12}{cit:>18}"
              f"{r['wait_safe']:>7.2f}{r['wait_risky']:>8.2f}{100 * r['discard_risky']:>10.1f}%"
              f"{r['welfare_healthy']:>8.3f} / {r['welfare_unhealthy']:.3f}"
              f"{r['group_pooled_healthy']:>+8.3f} / {r['group_pooled_unhealthy']:+.3f} +- "
              f"{r['group_pooled_unhealthy_ci95']:.3f}  {bound}")
    print("rnds with + : used every round without meeting the stopping rule")
    return t


if __name__ == "__main__" and args.summary:
    with recorded_output() as out:
        merged = summary()
    save_result("scenarios_summary", out.text(), table=merged)
elif __name__ == "__main__":
    with recorded_output() as out:
        row = run_cell()
    save_result(CELL, out.text(), table=pd.DataFrame([row]))
