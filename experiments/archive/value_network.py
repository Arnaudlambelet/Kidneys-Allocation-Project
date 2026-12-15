"""Value network vs tabular Q-learning: same targets, W(wait, delta, nu) by a small MLP.

    python experiments/value_network.py --level 0         # 500 patients/year, both starts (~25 min)
    python experiments/value_network.py --level 1
    python experiments/value_network.py --level 0 --agents value_network --start accept

Agents: qlearning (tabular W per wait bin, the reference), value_network (one network per type),
value_network_shared (one network for both types; delta and nu tell them apart). Starts: accept =
"accept every risky kidney", refuse = "refuse every risky kidney". No explorers.
Each trained profile is certified with diagnostics.certify: regime, outcomes on 5 evaluation
worlds, per type the one-patient gain, the whole-type gain, a small group on the pooled Bellman
best response (the reference test), the agreement with Bellman, the rules, and the mean
|W - V*| on [0, 2) years. Then a summary table and each network minus qlearning from the same
start on the same evaluation worlds (paired, 95% CI).
What to expect: level 0, equilibrium 1 from both starts (one-patient gain 0, on-path agreement
>= 95%); level 1, the outcomes of the tabular learners (not an equilibrium: the small group gains
about +0.15, finding 1 of step 10). Output saved in results/value_network/ (output.save_result).
"""
import argparse
import sys
import time
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train
from kidneysim.output import recorded_output, save_result
from kidneysim.metrics import compare
from kidneysim.diagnostics import certify, compare_values

AGENTS = {"qlearning": ("qlearning", "qlearning_selective"),
          "value_network": ("value_network", "value_network_selective"),
          "value_network_shared": ("value_network_shared", "value_network_shared_selective")}
OUTCOMES = ["wait_safe", "wait_risky", "discard_risky", "kappa_risky", "welfare_healthy", "welfare_unhealthy"]

parser = argparse.ArgumentParser()
parser.add_argument("--level", type=int, choices=[0, 1], default=0)
parser.add_argument("--agents", nargs="+", choices=list(AGENTS), default=list(AGENTS))
parser.add_argument("--start", choices=["accept", "refuse", "both"], default="both")
parser.add_argument("--scale", type=int, default=500, help="patients per year")
parser.add_argument("--rounds", type=int, default=30, help="most training rounds")
parser.add_argument("--group-share", type=float, default=0.03, help="size of the small test group")
args = parser.parse_args()
PER_ROUND = 2 if args.scale <= 500 else 1
ENV_SEEDS = [2000, 2001, 2002, 2003] if args.scale <= 500 else [2000]
EVAL_SEEDS = [0, 1, 2, 3, 4]


def learned_values(pol):
    """W on the 0.05-year wait bins: the table, or the network at the middle of each bin."""
    return pol.grid_W() if hasattr(pol, "grid_W") else pol.W


def show(p, outcomes, rows, pols):
    o = outcomes
    print(f"    regime {o['regime']} (risky discarded per world: {', '.join(f'{x:.2f}' for x in o['discards'])})")
    print(f"    T_safe {o['wait_safe']:.3f}  T_risky {o['wait_risky']:.3f}  risky discarded {100 * o['discard_risky']:.1f}%"
          + (f"  kappa of risky {o['kappa_risky']:.3f}" if p.eta > 0 else "")
          + f"  welfare healthy {o['welfare_healthy']:.3f}, unhealthy {o['welfare_unhealthy']:.3f}")
    print(f"    {'type':<10}{'gain, one patient':>20}{'gain, whole type':>20}{'small group, pooled BR':>25}"
          f"{'on-path':>9}{'|W - V*| [0,2)':>16}")
    pm = lambda g: f"{g['mean']:+.4f} +- {g['ci95']:.4f}"
    for j, r in enumerate(rows):
        _, gap = compare_values(learned_values(pols[j]), r["own"].V)
        print(f"    {r['type']:<10}{pm(r['one_patient']):>20}{pm(r['whole_type']):>20}{pm(r['group_pooled']):>25}"
              f"{r['agree_on_path']:>9.1%}{gap:>16.4f}")
    what = "risky kidneys accepted" if p.eta == 0 else "most declined risky kidney accepted at waits 0, 0.2, ..., 1.5"
    for r in rows:
        print(f"    {r['type']:<10}{what}: rule {r['rule']}; own-offer best response {r['own_rule']}")


def main():
    starts = ["accept", "refuse"] if args.start == "both" else [args.start]
    config = f"configs/level{args.level}.yaml"
    print(f"Level {args.level} ({config}), {args.scale} patients/year, {PER_ROUND} world(s) per training round, "
          f"{len(ENV_SEEDS)} environment world(s) for Bellman, {len(EVAL_SEEDS)} evaluation worlds, no explorers")
    results, table = {}, []
    for agent in args.agents:
        for start in starts:
            p = rescale(load_config(config), args.scale)
            p.policy = AGENTS[agent][0 if start == "accept" else 1]
            mech, pols = make_mechanism(p), make_policies(p)
            clock = time.time()
            rounds = len(train(p, mech, pols, rounds=args.rounds, per_round=PER_ROUND))
            seconds = time.time() - clock
            print(f"\n=== {agent}, start {start} ===")
            print(f"    {'did not converge within' if rounds == args.rounds else 'stopped after'} {rounds} rounds "
                  f"({seconds:.0f} s of training)")
            summaries, outcomes, rows = certify(p, mech, pols, ENV_SEEDS, EVAL_SEEDS, args.group_share)
            show(p, outcomes, rows, pols)
            results[(agent, start)] = summaries
            table.append((agent, start, rounds, seconds, outcomes, rows))

    print("\n=== summary (healthy / unhealthy; small group on the pooled Bellman best response) ===")
    print(f"{'agent':<22}{'start':<8}{'rounds':>6}{'train s':>8}  {'regime':<12}{'T_safe':>7}{'T_risky':>8}"
          f"{'risky disc.':>12}{'welfare':>15}{'one patient':>17}{'small group':>17}{'on-path':>12}")
    for agent, start, rounds, seconds, o, rows in table:
        one = " / ".join(f"{r['one_patient']['mean']:+.3f}" for r in rows)
        group = " / ".join(f"{r['group_pooled']['mean']:+.3f}" for r in rows)
        path = " / ".join(f"{r['agree_on_path']:.0%}" for r in rows)
        print(f"{agent:<22}{start:<8}{rounds:>6}{seconds:>8.0f}  {o['regime']:<12}{o['wait_safe']:>7.3f}"
              f"{o['wait_risky']:>8.3f}{100 * o['discard_risky']:>11.1f}%"
              f"{o['welfare_healthy']:>8.3f} / {o['welfare_unhealthy']:.3f}{one:>17}{group:>17}{path:>12}")

    pairs = [(key, ("qlearning", key[1])) for key in results if key[0] != "qlearning" and ("qlearning", key[1]) in results]
    if pairs:
        print("\n=== each network minus qlearning, same start, same evaluation worlds (paired, 95% CI) ===")
        shown = [q for q in OUTCOMES if q != "kappa_risky" or args.level == 1]
        for key, base in pairs:
            d = compare(results[base], results[key])
            print(f"  {key[0]} - qlearning, start {key[1]}: "
                  + ", ".join(f"{q} {d.loc[q, 'mean']:+.4f} +- {d.loc[q, 'ci95']:.4f}" for q in shown))


if __name__ == "__main__":
    name = (f"level{args.level}" + ("" if len(args.agents) == len(AGENTS) else "_" + "_".join(args.agents))
            + (f"_{args.start}" if args.start != "both" else "") + (f"_scale{args.scale}" if args.scale != 500 else ""))
    with recorded_output() as out:
        main()
    save_result(name, out.text())
