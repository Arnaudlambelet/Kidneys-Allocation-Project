"""Agents: what does each learning rule (or fixed profile) reach, and is it an equilibrium?

    python experiments/agents.py --agent all --level 0          # 500 patients/year, both starts
    python experiments/agents.py --agent all --level 1
    python experiments/agents.py --agent qlearning --level 0 --details
    python experiments/agents.py --agent bandit --level 0 --start refuse --rounds 40 --no-early-stop --details
    python experiments/agents.py --agent bandit --level 0 --bandit-algorithm exp3 --details
    python experiments/agents.py --agent all --level 0 --scale 2000
    python experiments/agents.py --agent threshold --level 0 --horizon 40 --warmup 20 --eval-worlds 3 --details
    python experiments/agents.py --agent threshold qlearning bandit --level 1 --mechanism pi --explorers 0 --eval-worlds 10
    python experiments/agents.py --summary "level1_mechanism-*" "level1_threshold"   # merge their CSV rows

Agents: threshold (LearnedThreshold), qlearning (QLearning), bandit (ThresholdBandit, Hedge),
fixed (AJQ's strategy profiles: everyone accepts everything, equilibrium-1 rules, equilibrium-2
rules), all. Starts of the learners: accept = "accept every risky kidney", refuse = "refuse every
risky kidney". Explorers (late, fading; see Policy.explorers_decline): the bandit always plays
with 5% (part of its design); threshold and qlearning without at level 0, without and with 5% at
level 1; --explorers overrides for threshold and qlearning only.
Mechanisms (--mechanism, FCFS by default): fcfs, batch5, batch10, oracle, predictor, pi,
fcfs_random_<f> (FCFS for a share f of the offer budget, then random order; f in 0, 0.05, 0.1, 0.25,
0.5) and fcfs_eps10 (control: FCFS with 10 times more rounds before expiry). Qlearning's targets and
the bandit's replay assume that a patient's offers do not depend on her own declines: under Pi and
screening they are biased, and the output says so. A learner that uses every round without meeting
its stopping rule shows its last 5 rounds (rule and outcomes). Each run also saves one CSV row per
profile next to its text; --summary merges the rows of several runs into one table.

For every profile, diagnostics.certify: the regime, the outcomes on the evaluation worlds, and per
type the one-patient gain (Bellman from the type's own offers), the whole-type gain, small groups
playing the own-offer and the pooled Bellman best response (the reference test), the agreement
with Bellman, and the rules (the pooled best response is the reference). Then a summary table
and each agent next to the threshold learner from the same start (paired).
--details adds the per-round trace, the learned values next to Bellman's V*, the bandit's
statistics (time-averaged strategy, replayed samples, regret, arm minus "never" on paired replay)
and the risky kidneys discarded in 10 frozen worlds.
Above 500 patients/year: one world per round and one environment world for Bellman (the offers
log grows with the scale). The output is saved in results/agents/ (output.save_result).
"""
import argparse
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train, evaluate
from kidneysim.output import make_tables, recorded_output, save_result
from kidneysim.metrics import summarize, aggregate, compare
from kidneysim.diagnostics import certify, compare_values, accept_intervals, probe_grid, risky_boundary
from kidneysim.theory import level0_fluid_values

LEARNERS = {"threshold": ("learned", "learned_selective"), "qlearning": ("qlearning", "qlearning_selective"),
            "bandit": ("bandit", "bandit_selective")}
# fixed profiles: (default policy, policy of the unhealthy, key in theory.level0_fluid_values)
FIXED = {"accept everything": ("accept_all", None, "accept_all"),
         "AJQ equilibrium-1 rules": ("safe_only", "accept_all", "eq1"),
         "AJQ equilibrium-2 rules": ("safe_only", None, "eq2")}
OUTCOMES = ["wait_safe", "wait_risky", "discard_risky", "kappa_risky", "welfare_healthy", "welfare_unhealthy"]
# mechanism name -> (registry name, parameters set on Params, factor on expiry_rounds)
MECHANISMS = {"fcfs": ("fcfs", {}, 1), "batch5": ("batch", {"batch_size": 5}, 1),
              "batch10": ("batch", {"batch_size": 10}, 1), "oracle": ("oracle", {}, 1),
              "predictor": ("predictor", {}, 1), "pi": ("pi", {}, 1), "pi_literal": ("pi_literal", {}, 1), "fcfs_eps10": ("fcfs", {}, 10)}
MECHANISMS.update({f"fcfs_random_{f:g}": ("fcfs_then_random", {"fcfs_share": f}, 1)
                   for f in (0.0, 0.05, 0.1, 0.25, 0.5)})

parser = argparse.ArgumentParser()
parser.add_argument("--agent", nargs="+", choices=list(LEARNERS) + ["fixed", "all"], default=["all"])
parser.add_argument("--mechanism", choices=list(MECHANISMS), default="fcfs")
parser.add_argument("--summary", nargs="+", default=None, help="merge the CSV rows of results/agents/<pattern>.csv")
parser.add_argument("--level", type=int, choices=[0, 1], default=0)
parser.add_argument("--start", choices=["accept", "refuse", "both"], default="both")
parser.add_argument("--scale", type=int, default=500, help="patients per year")
parser.add_argument("--explorers", type=float, default=None, help="share of explorers (default: see above)")
parser.add_argument("--rounds", type=int, default=30, help="most training rounds")
parser.add_argument("--no-early-stop", action="store_true", help="always train --rounds rounds")
parser.add_argument("--horizon", type=float, default=None)
parser.add_argument("--warmup", type=float, default=None)
parser.add_argument("--eval-worlds", type=int, default=5, help="evaluation worlds (seeds 0, 1, ...)")
parser.add_argument("--group-share", type=float, default=0.03, help="size of the small test group")
parser.add_argument("--bandit-algorithm", choices=["hedge", "exp3"], default="hedge")
parser.add_argument("--details", action="store_true")
args = parser.parse_args()

PER_ROUND = 2 if args.scale <= 500 else 1
ENV_SEEDS = [2000, 2001, 2002, 2003] if args.scale <= 500 else [2000]
EVAL_SEEDS = list(range(args.eval_worlds))
CONFIG = "configs/level0.yaml" if args.level == 0 else "configs/level1.yaml"


def make_params():
    p = rescale(load_config(CONFIG), args.scale)
    p.horizon = args.horizon if args.horizon is not None else p.horizon
    p.warmup = args.warmup if args.warmup is not None else p.warmup
    p.mechanism, settings, factor = MECHANISMS[args.mechanism]
    for key, value in settings.items():
        setattr(p, key, value)
    p.expiry_rounds *= factor
    return p


def explorer_shares(agent):
    if agent == "bandit":
        return [0.05]
    if args.explorers is not None:
        return [args.explorers]
    return [0.0] if args.level == 0 else [0.0, 0.05]


def decision(policy, p, j):
    """Short text of what a policy does with risky kidneys, for the per-round trace."""
    if hasattr(policy, "best_arm"):
        return f"arm {policy.arms[policy.best_arm()]:g} ({policy.weights()[policy.best_arm()]:.2f})"
    if p.eta == 0:
        return accept_intervals(policy, probe_grid(p, j))
    return f"d <= {risky_boundary(policy, p, j, [0.6])[0]} at 0.6"


def train_learner(agent, start, explorers):
    p = make_params()
    p.policy, p.explorers = LEARNERS[agent][0 if start == "accept" else 1], explorers
    p.bandit_algorithm = args.bandit_algorithm
    mech, pols = make_mechanism(p), make_policies(p)

    lines = []

    def trace(r, batch, policies):
        m = aggregate([summarize(make_tables(raw, inst, p), p) for inst, raw in batch])["mean"]
        lines.append(f"    round {r + 1:>2}  healthy: {decision(policies[0], p, 0):<22} unhealthy: "
                     f"{decision(policies[1], p, 1):<22} T_safe {m['wait_safe']:5.2f}  T_risky {m['wait_risky']:5.2f}  "
                     f"risky discarded {100 * m['discard_risky']:5.1f}%  all discarded {100 * m['discard_all']:5.1f}%  "
                     f"risky to unhealthy {100 * m['risky_to_unhealthy']:5.1f}%")
        if args.details:
            print(lines[-1])

    patience, min_rounds = (args.rounds + 1, args.rounds) if args.no_early_stop else (3, 8)
    history = train(p, mech, pols, rounds=args.rounds, per_round=PER_ROUND, patience=patience,
                    min_rounds=min_rounds, on_round=trace)
    return p, mech, pols, len(history), lines


def fixed_profile(name):
    p = make_params()
    default, unhealthy, _ = FIXED[name]
    p.policy, p.patient_types[1].policy = default, unhealthy
    return p, make_mechanism(p), make_policies(p)


def show(p, mech, pols, outcomes, rows, theory=None):
    """The certification block of one profile."""
    o = outcomes
    print(f"    regime {o['regime']} (risky discarded per world: {', '.join(f'{x:.2f}' for x in o['discards'])})")
    print(f"    T_safe {o['wait_safe']:.3f}  T_risky {o['wait_risky']:.3f}  risky discarded "
          f"{100 * o['discard_risky']:.1f}%  all discarded {100 * o['discard_all']:.1f}%"
          + (f"  kappa of risky {o['kappa_risky']:.3f}" if p.eta > 0 else "") +
          f"  welfare healthy {o['welfare_healthy']:.3f}, unhealthy {o['welfare_unhealthy']:.3f}"
          + (f"  (fluid theory {theory['welfare_healthy']:.3f} / {theory['welfare_unhealthy']:.3f})" if theory else ""))
    print(f"    {'type':<10}{'V^pi(0)':>8}{'V*(0)':>8}{'one patient (own)':>20}{'gain, whole type':>20}"
          f"{'small group, own BR':>22}{'small group, pooled BR':>25}{'agree':>8}{'on-path':>9}{'pooled':>8}")
    pm = lambda g: f"{g['mean']:+.4f} +- {g['ci95']:.4f}"
    for r in rows:
        print(f"    {r['type']:<10}{r['value_policy']:>8.3f}{r['value_best']:>8.3f}{pm(r['one_patient']):>20}"
              f"{pm(r['whole_type']):>20}{pm(r['group_own']):>22}{pm(r['group_pooled']):>25}"
              f"{r['agree_uniform']:>8.1%}{r['agree_on_path']:>9.1%}{r['agree_pooled_on_path']:>8.1%}")
    print("    one patient (own): Bellman on the type's own offers, optimistic (V* >= V^pi by construction); "
          "agree / on-path: own-offer best response; pooled: on-path agreement with the pooled best response on "
          "risky offers")
    what = "risky kidneys accepted" if p.eta == 0 else "most declined risky kidney accepted at waits 0, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.5"
    for r in rows:
        print(f"    {r['type']:<10}{what}: rule {r['rule']}; own-offer best response {r['own_rule']}; "
              f"pooled best response {r['pooled_rule']}")


def details(p, mech, pols, rows):
    """What --details adds after the certification."""
    for j, r in enumerate(rows):
        values = getattr(pols[j], "W", getattr(pols[j], "V", None))
        if values is not None and not hasattr(pols[j], "best_arm") and hasattr(values, "__len__"):
            table, gap = compare_values(values, r["own"].V)
            print(f"    {r['type']}: learned value of waiting (a) vs Bellman V*(t) (b), mean |diff| on [0, 2) = {gap:.4f}")
            print("      " + table.round(3).to_string(index=False).replace("\n", "\n      "))
        b = pols[j]
        if hasattr(b, "best_arm"):
            h = {k: np.array(v) for k, v in b.history.items()}
            regret = b.regret()
            marks = sorted({m for m in (1, 2, 4, 8, 16) if m <= len(regret)} | {len(regret)})
            print(f"    {r['type']}: time-averaged strategy over arms {b.arms.tolist()}: "
                  f"{np.round(b.average_strategy(), 2).tolist()}")
            print(f"      replayed samples per arm per round (mean): {h['samples'].mean(axis=0).astype(int).tolist()}")
            print(f"      cumulative regret after rounds {marks}: {[round(float(regret[m - 1]), 3) for m in marks]}")
            for m in sorted({1, 8, len(h['played'])} & set(range(1, len(h['played']) + 1))):
                diff, error = h["versus_never"][m - 1], h["versus_never_error"][m - 1]
                print(f"      round {m}, arm minus never on paired replay: " +
                      ", ".join(f"{x:g}: {d:+.4f} +- {1.96 * e:.4f}" for x, d, e in zip(b.arms, diff, error)))
            diffs = h["versus_never"]
            if len(diffs) > 1:
                half = 1.96 * diffs.std(axis=0, ddof=1) / np.sqrt(len(diffs))
                print("      over all rounds: " + ", ".join(f"{x:g}: {d:+.4f} +- {e:.4f}"
                                                         for x, d, e in zip(b.arms, diffs.mean(axis=0), half)))
    discards = ", ".join(f"{run['discard_risky']:.2f}" for run in evaluate(p, mech, pols, list(range(10))))
    print(f"    frozen rule, risky discarded in 10 worlds: {discards}")


def csv_row(agent, start, explorers, rounds, converged, biased, outcomes, rows):
    """The numbers of one profile, for the merged summary."""
    row = {"mechanism": args.mechanism, "agent": agent, "start": start, "explorers": explorers,
           "rounds": rounds, "converged": converged, "regime": outcomes["regime"],
           "bellman_valid": outcomes["bellman_valid"], "biased_targets": biased,
           "discards_per_world": " ".join(f"{x:.2f}" for x in outcomes["discards"])}
    row.update({q: outcomes[q] for q in OUTCOMES + ["discard_all", "cit_all"]})
    for r in rows:
        t = r["type"]
        for key in ("whole_type", "group_own", "group_pooled"):
            row[f"{key}_{t}"], row[f"{key}_{t}_ci95"] = r[key]["mean"], r[key]["ci95"]
        row[f"agree_on_path_{t}"], row[f"rule_{t}"] = r["agree_on_path"], str(r["rule"])
        row[f"agree_pooled_on_path_{t}"] = r["agree_pooled_on_path"]
        row[f"pooled_rule_{t}"] = str(r["pooled_rule"])
    return row


def summary(patterns):
    """Merge the CSV rows saved by several runs (results/agents/<pattern>.csv) into one table."""
    files = sorted({f for pattern in patterns for f in glob.glob(str(Path("results") / "agents" / f"{pattern}.csv"))})
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"Summary of {len(files)} runs ({len(t)} profiles): {', '.join(Path(f).stem for f in files)}")
    print("small group: gain of a 3% group on the pooled Bellman best response (own offers where the order "
          "depends on the type), healthy / unhealthy; * = biased targets (qlearning, bandit under Pi or screening)")
    print(f"\n{'mechanism':<18}{'agent':<10}{'start':<7}{'rounds':>7}  {'regime':<12}{'T_safe':>7}{'T_risky':>8}"
          f"{'risky disc.':>12}{'kappa':>7}{'CIT h':>7}{'welfare':>16}{'small group':>18}{'whole type':>18}"
          f"{'on-path own':>14}{'pooled (u)':>11}")
    for _, r in t.iterrows():
        rounds = f"{r['rounds']}{'' if r['converged'] else '+'}"
        print(f"{r['mechanism']:<18}{r['agent'] + ('*' if r['biased_targets'] else ''):<10}{r['start']:<7}{rounds:>7}  "
              f"{r['regime']:<12}{r['wait_safe']:>7.3f}{r['wait_risky']:>8.3f}{100 * r['discard_risky']:>11.1f}%"
              f"{r['kappa_risky']:>7.3f}{r['cit_all']:>7.1f}{r['welfare_healthy']:>8.3f} / {r['welfare_unhealthy']:.3f}"
              f"{r['group_pooled_healthy']:>+9.3f} / {r['group_pooled_unhealthy']:+.3f}"
              f"{r['whole_type_healthy']:>+9.3f} / {r['whole_type_unhealthy']:+.3f}"
              f"{r['agree_on_path_healthy']:>8.0%} / {r['agree_on_path_unhealthy']:.0%}"
              f"{r.get('agree_pooled_on_path_unhealthy', np.nan):>10.0%}")
    print("rounds with + : used every round without meeting the stopping rule; whole type: gain when every patient "
          "of the type switches to the own-offer best response; pooled (u): on-path agreement of the unhealthy with "
          "the pooled best response on risky offers")
    return t


def main():
    agents = list(LEARNERS) + ["fixed"] if "all" in args.agent else args.agent
    starts = ["accept", "refuse"] if args.start == "both" else [args.start]
    results, table, csv_rows = {}, [], []
    print(f"Level {args.level} ({CONFIG}), mechanism {args.mechanism}, {args.scale} patients/year, {PER_ROUND} "
          f"world(s) per training round, {len(ENV_SEEDS)} environment world(s) for Bellman, "
          f"{len(EVAL_SEEDS)} evaluation worlds")
    for agent in agents:
        if agent == "fixed":
            fluid = level0_fluid_values(make_params()) if args.level == 0 else {}
            for name, (_, _, key) in FIXED.items():
                print(f"\n=== fixed: {name} ===")
                p, mech, pols = fixed_profile(name)
                summaries, outcomes, rows = certify(p, mech, pols, ENV_SEEDS, EVAL_SEEDS, args.group_share)
                show(p, mech, pols, outcomes, rows, fluid.get(key))
                table.append((f"fixed: {name}", "-", "-", "-", outcomes, rows))
                csv_rows.append(csv_row(f"fixed: {name}", "-", np.nan, 0, True, False, outcomes, rows))
            continue
        for start in starts:
            for explorers in explorer_shares(agent):
                print(f"\n=== {agent}, start {start}, explorers {100 * explorers:.0f}% ===")
                p, mech, pols, rounds, lines = train_learner(agent, start, explorers)
                converged = not (rounds == args.rounds and not args.no_early_stop)
                print(f"    {'stopped after' if converged else 'did not converge within'} {rounds} rounds")
                if not converged and not args.details:
                    print("    last 5 rounds (rule and outcomes in the training worlds):")
                    print("\n".join(lines[-5:]))
                biased = agent in ("qlearning", "bandit") and (mech.offers_depend_on_decisions
                                                               or mech.excludes_risky_decliners)
                if biased:
                    print(f"    biased targets: {agent} assumes that a patient's offers do not depend on her "
                          f"own declines, not true under {args.mechanism}")
                summaries, outcomes, rows = certify(p, mech, pols, ENV_SEEDS, EVAL_SEEDS, args.group_share)
                if not outcomes["bellman_valid"]:
                    print("    Bellman numbers not valid here (the order depends on the decisions): judge "
                          "with the small groups")
                show(p, mech, pols, outcomes, rows)
                csv_rows.append(csv_row(agent, start, explorers, rounds, converged, biased, outcomes, rows))
                if args.details:
                    details(p, mech, pols, rows)
                results[(agent, start, explorers)] = summaries
                table.append((agent, start, f"{100 * explorers:.0f}%", rounds, outcomes, rows))

    print("\n=== summary (gains: healthy / unhealthy; whole type: the type switches to the own-offer best response; "
          "small group on the pooled Bellman best response; on-path: own-offer agreement; pooled: agreement with the "
          "pooled best response on risky offers) ===")
    print(f"{'profile':<30}{'start':<8}{'expl.':<7}{'rounds':>6}  {'regime':<12}{'T_safe':>7}{'T_risky':>8}"
          f"{'risky disc.':>12}{'welfare':>15}{'whole type':>18}{'small group':>18}{'on-path':>14}{'pooled':>14}")
    for name, start, expl, rounds, o, rows in table:
        one = " / ".join(f"{r['whole_type']['mean']:+.3f}" for r in rows)
        pooled = " / ".join(f"{r['agree_pooled_on_path']:.0%}" for r in rows)
        group = " / ".join(f"{r['group_pooled']['mean']:+.3f}" for r in rows)
        path = " / ".join(f"{r['agree_on_path']:.0%}" for r in rows)
        print(f"{name:<30}{start:<8}{expl:<7}{str(rounds):>6}  {o['regime']:<12}{o['wait_safe']:>7.3f}"
              f"{o['wait_risky']:>8.3f}{100 * o['discard_risky']:>11.1f}%"
              f"{o['welfare_healthy']:>8.3f} / {o['welfare_unhealthy']:.3f}{one:>18}{group:>18}{path:>14}{pooled:>14}")

    pairs = [(key, ("threshold", key[1], key[2])) for key in results if key[0] != "threshold"]
    pairs = [(key, base if base in results else ("threshold", key[1], 0.0)) for key, base in pairs]
    pairs = [(key, base) for key, base in pairs if base in results]
    if pairs:
        print("\n=== each agent minus the threshold learner, same start, same evaluation worlds (paired, 95% CI) ===")
        for key, base in pairs:
            d = compare(results[base], results[key])
            shown = [q for q in OUTCOMES if q != "kappa_risky" or args.level == 1]
            print(f"  {key[0]} (explorers {100 * key[2]:.0f}%) - threshold (explorers {100 * base[2]:.0f}%), start "
                  f"{key[1]}: " + ", ".join(f"{q} {d.loc[q, 'mean']:+.3f} +- {d.loc[q, 'ci95']:.3f}" for q in shown))
    return csv_rows


if __name__ == "__main__" and args.summary:
    with recorded_output() as out:
        merged = summary(args.summary)
    save_result("headline_summary", out.text(), table=merged)
    sys.exit()

if __name__ == "__main__":
    name = (f"level{args.level}" + (f"_mechanism-{args.mechanism}" if args.mechanism != "fcfs" else "")
            + f"_{'_'.join(args.agent)}" + (f"_{args.start}" if args.start != "both" else "")
            + (f"_{args.bandit_algorithm}" if args.bandit_algorithm != "hedge" else "")
            + (f"_scale{args.scale}" if args.scale != 500 else ""))
    with recorded_output() as out:
        rows = main()
    save_result(name, out.text(), table=pd.DataFrame(rows))
