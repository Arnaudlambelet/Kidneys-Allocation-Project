"""nu drawn per patient: does a value of waiting that depends on nu (shared value network) help?

    python experiments/nu_per_patient.py --level 0                       # spreads from the config (0.2 / 0.2)
    python experiments/nu_per_patient.py --level 0 --spread 0.3 0.4      # healthy 0.1-0.7, unhealthy 0.2-1.0
    python experiments/nu_per_patient.py --level 1

nu ~ Uniform(nu - spread, nu + spread) per patient (configs/level<k>_nu_spread.yaml; --spread overrides
the healthy and unhealthy spreads). Agents: threshold (LearnedThreshold) and qlearning (one value of
waiting V(wait) per type, an average over nu; they DO use each patient's own nu on the accept side:
accept iff nu_i kappa(d) >= V(wait)) vs value_network_shared (one network for both types,
W(wait, delta, nu): the value of waiting itself depends on the patient's nu). Both starts.

Per profile: diagnostics.certify, then
  - the small group on the pooled Bellman best response, drawn like the type (same nu
    distribution, as diagnostics.small_group_deviation does since the dataclasses.replace fix),
    overall and by nu third (small_group below). Bellman is not nu-aware (one V*(wait) per type),
    so its one-patient and whole-type gains are approximate, and the on-path agreement with
    Bellman is NOT reported for these runs;
  - welfare by third of each type's nu range, and the rule at the middle of each third;
  - cross test (qlearning world, same start): a 3% group of each type plays the frozen network rule.
Then each agent minus qlearning and minus threshold, same start, same 5 evaluation worlds (paired).
Output saved in results/nu_per_patient/ (output.save_result). One thread per process.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")      # other sessions share the machine
import argparse
import copy
import dataclasses
import sys
import time
import numpy as np
import torch
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.base import Policy
from kidneysim.training import train, evaluate
from kidneysim.output import recorded_output, save_result
from kidneysim.metrics import compare, mean_ci
from kidneysim.diagnostics import certify, accept_intervals, probe_grid, acceptance_boundary

torch.set_num_threads(1)
AGENTS = {"threshold": ("learned", "learned_selective"), "qlearning": ("qlearning", "qlearning_selective"),
          "value_network_shared": ("value_network_shared", "value_network_shared_selective")}
THIRDS = ["low", "mid", "high"]

parser = argparse.ArgumentParser()
parser.add_argument("--level", type=int, choices=[0, 1], default=0)
parser.add_argument("--spread", nargs=2, type=float, default=None, metavar=("HEALTHY", "UNHEALTHY"))
parser.add_argument("--start", choices=["accept", "refuse", "both"], default="both")
parser.add_argument("--scale", type=int, default=500, help="patients per year")
parser.add_argument("--rounds", type=int, default=30, help="most training rounds")
parser.add_argument("--group-share", type=float, default=0.03, help="size of the small test group")
args = parser.parse_args()
PER_ROUND = 2 if args.scale <= 500 else 1
ENV_SEEDS = [2000, 2001, 2002, 2003] if args.scale <= 500 else [2000]
EVAL_SEEDS = [0, 1, 2, 3, 4]


def make_params():
    p = rescale(load_config(f"configs/level{args.level}_nu_spread.yaml"), args.scale)
    if args.spread:
        for t, s in zip(p.patient_types, args.spread):
            t.nu_spread = s
    return p


def small_group(params, mechanism, policies, j, rule, seeds, share):
    """diagnostics.small_group_deviation (the group drawn like type j, same nu distribution), with
    the gain of the group over type j also by nu third."""
    share = min(share, params.patient_types[j].share / 2)
    q = copy.deepcopy(params)
    q.patient_types[j].share -= share
    q.patient_types.append(dataclasses.replace(params.patient_types[j], name="deviant", share=share, policy=None))
    runs = evaluate(q, mechanism, list(policies) + [rule], seeds)
    name = params.patient_types[j].name
    out = {"all": mean_ci([s["welfare_deviant"] - s[f"welfare_{name}"] for s in runs])}
    for k in THIRDS:
        out[k] = mean_ci([s[f"welfare_deviant_nu_{k}"] - s[f"welfare_{name}_nu_{k}"] for s in runs])
    return out


class AsType(Policy):
    """A frozen policy of type j, playing for a test group of another type index (same delta, nu)."""

    def __init__(self, policy, j):
        self.policy, self.j = policy, j

    def decide(self, obs, rng):
        return self.policy.decide(dict(obs, patient_type=np.full(len(obs["wait"]), self.j)), rng)

    def set_mode(self, mode):
        self.policy.set_mode(mode)


def nu_points(t):
    """The middle of each third of the type's nu range."""
    return t.nu - t.nu_spread + 2 * t.nu_spread * np.array([1 / 6, 1 / 2, 5 / 6])


def rule_at(policy, p, j, nu):
    """What the policy does with risky kidneys for a patient with this nu: the waits where a fresh
    one is accepted (level 0), or the most declined one accepted at waits 0, 0.2, ..., 1.5 (level 1)."""
    if p.eta == 0:
        grid = probe_grid(p, j)
        grid["nu"] = np.full(len(grid["wait"]), nu)
        return accept_intervals(policy, grid)
    waits = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5])
    grid = probe_grid(p, j, waits=waits + 0.025, d=np.arange(0, p.expiry_rounds + 1, 2))
    grid["nu"] = np.full(len(grid["wait"]), nu)
    return acceptance_boundary(policy, grid)["risky"].values.tolist()


def pm(x):
    return f"{x[0]:+.4f} +- {x[1]:.4f}"


def show(p, outcomes, rows, pols, groups):
    o = outcomes
    print(f"    regime {o['regime']} (risky discarded per world: {', '.join(f'{x:.2f}' for x in o['discards'])})")
    print(f"    T_safe {o['wait_safe']:.3f}  T_risky {o['wait_risky']:.3f}  risky discarded {100 * o['discard_risky']:.1f}%"
          + (f"  kappa of risky {o['kappa_risky']:.3f}" if p.eta > 0 else ""))
    for j, t in enumerate(p.patient_types):
        r, g = rows[j], groups[j]
        print(f"    {t.name:9s} welfare {o[f'welfare_{t.name}']:.4f} (nu thirds low/mid/high "
              + " / ".join(f"{o[f'welfare_{t.name}_nu_{k}']:.4f}" for k in THIRDS) + ")")
        print(f"              small group on the pooled Bellman best response: {pm(g['all'])} "
              f"(by nu third: " + ", ".join(pm(g[k]) for k in THIRDS) + ")")
        print(f"              Bellman (not nu-aware, approximate): one patient {r['one_patient']['mean']:+.4f}, "
              f"whole type {r['whole_type']['mean']:+.4f}")
        for nu in nu_points(t):
            print(f"              rule at nu {nu:.3f}: {rule_at(pols[j], p, j, nu)}")


def main():
    starts = ["accept", "refuse"] if args.start == "both" else [args.start]
    p0 = make_params()
    print("Bellman is not nu-aware (one value of waiting per type): its gains are approximate and the on-path "
          "agreement with Bellman is not reported for nu-spread runs.")
    print(f"Level {args.level}, {args.scale} patients/year, nu per patient: "
          + ", ".join(f"{t.name} Uniform({t.nu - t.nu_spread:.2f}, {t.nu + t.nu_spread:.2f})" for t in p0.patient_types)
          + f"; {len(EVAL_SEEDS)} evaluation worlds, no explorers")
    results, trained, table = {}, {}, []
    for start in starts:
        for agent in AGENTS:
            p = make_params()
            p.policy = AGENTS[agent][0 if start == "accept" else 1]
            mech, pols = make_mechanism(p), make_policies(p)
            clock = time.time()
            rounds = len(train(p, mech, pols, rounds=args.rounds, per_round=PER_ROUND))
            print(f"\n=== {agent}, start {start}: {'did not converge within' if rounds == args.rounds else 'stopped after'} "
                  f"{rounds} rounds ({time.time() - clock:.0f} s) ===")
            summaries, outcomes, rows = certify(p, mech, pols, ENV_SEEDS, EVAL_SEEDS, args.group_share)
            groups = [small_group(p, mech, pols, j, rows[j]["pooled"], EVAL_SEEDS, args.group_share)
                      for j in range(len(p.patient_types))]
            show(p, outcomes, rows, pols, groups)
            results[(agent, start)], trained[(agent, start)] = summaries, (p, mech, pols)
            table.append((agent, start, rounds, outcomes, groups))

        # cross test: in the qlearning world, a small group of each type plays the frozen network rule
        p, mech, pols = trained[("qlearning", start)]
        net = trained[("value_network_shared", start)][2]
        print(f"\n=== cross test, start {start}: in the qlearning world, a {100 * args.group_share:.0f}% group of each "
              f"type plays the frozen shared-network rule (gain over the type, overall and by nu third) ===")
        for j, t in enumerate(p.patient_types):
            g = small_group(p, mech, pols, j, AsType(net[j], j), EVAL_SEEDS, args.group_share)
            print(f"    {t.name:9s} {pm(g['all'])}  (low {pm(g['low'])}, mid {pm(g['mid'])}, high {pm(g['high'])})")

    names = [t.name for t in p0.patient_types]
    print("\n=== summary (small group on the pooled Bellman best response) ===")
    print(f"{'agent':<22}{'start':<8}{'rounds':>6}  {'regime':<12}{'T_safe':>7}{'T_risky':>8}{'risky disc.':>12}"
          f"{'welfare':>17}{'small group':>19}")
    for agent, start, rounds, o, groups in table:
        print(f"{agent:<22}{start:<8}{rounds:>6}  {o['regime']:<12}{o['wait_safe']:>7.3f}{o['wait_risky']:>8.3f}"
              f"{100 * o['discard_risky']:>11.1f}%{o[f'welfare_{names[0]}']:>9.4f} / {o[f'welfare_{names[1]}']:.4f}"
              f"{groups[0]['all'][0]:>+10.4f} / {groups[1]['all'][0]:+.4f}")

    shown = ["wait_safe", "wait_risky", "discard_risky"] + (["kappa_risky"] if args.level == 1 else []) + \
            [f"welfare_{n}" + s for n in names for s in [""] + [f"_nu_{k}" for k in THIRDS]]
    print("\n=== paired differences, same start, same evaluation worlds (95% CI) ===")
    for start in starts:
        for a, b in [("qlearning", "value_network_shared"), ("threshold", "value_network_shared"),
                     ("threshold", "qlearning")]:
            d = compare(results[(a, start)], results[(b, start)])
            print(f"  {b} - {a}, start {start}:")
            for q in shown:
                print(f"      {q:28s} {d.loc[q, 'mean']:+.4f} +- {d.loc[q, 'ci95']:.4f}")


if __name__ == "__main__":
    tag = f"_spread{args.spread[0]:g}_{args.spread[1]:g}" if args.spread else ""
    name = f"level{args.level}{tag}" + (f"_{args.start}" if args.start != "both" else "") + \
           (f"_scale{args.scale}" if args.scale != 500 else "")
    with recorded_output() as out:
        main()
    save_result(name, out.text())
