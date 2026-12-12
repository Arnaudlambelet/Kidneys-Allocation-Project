"""Pure profiles at level 1: where is the tipping point between the uncongested list and the
congested one?

    python experiments/profiles.py                                  # 500 patients/year, ~6 min
    python experiments/profiles.py --scale 2000 --shares 0 0.05 0.1 0.5
    python experiments/profiles.py --scale 2000 --shares 0.05 --group-share 0.005

The healthy accept safe kidneys only. A share s of the unhealthy refuse every risky kidney (s = 1:
the congested profile); the others accept risky kidneys while their wait is below --cutoff years and
wait for a safe one afterwards (s = 0: the uncongested profile with the safe route at long waits).
For each s: outcomes (risky discarded in each world shows whether the list tips) and, for each
sub-group, the small-group test: a group like it plays the pooled Bellman best response, or the
other sub-group's rule. The printed output is saved in results/profiles/ (output.save_result).
"""
import argparse
import sys
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale, PatientType
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies.bellman import best_response
from kidneysim.policies.fixed import safe_only
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.training import evaluate
from kidneysim.output import recorded_output, save_result
from kidneysim.metrics import aggregate
from kidneysim.diagnostics import environment_batch, small_group_deviation

parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=int, default=500, help="patients per year")
parser.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0],
                    help="shares s of the unhealthy who refuse every risky kidney")
parser.add_argument("--cutoff", type=float, default=0.8, help="wait until which the others accept risky kidneys")
parser.add_argument("--group-share", type=float, default=0.03, help="size of the small test group")
parser.add_argument("--eval-worlds", type=int, default=5, help="evaluation worlds (seeds 0, 1, ...)")
args = parser.parse_args()
SCALE = args.scale
ENV_SEEDS = [2000, 2001, 2002, 2003] if SCALE <= 500 else [2000]
EVAL_SEEDS = list(range(args.eval_worlds))


def wait_cutoff_rule(j, p, cutoff):
    """Fixed rule for type j: accept any risky kidney while wait < cutoff, then only fresh safe
    kidneys (a LearnedThreshold whose values are frozen at 0 before the cutoff, 1 after)."""
    rule = LearnedThreshold(j, p)
    rule.V = np.where(rule.bins < cutoff, 0.0, 1.0)
    return rule


def pure_profiles(cutoff, shares, group_share):
    print(f"=== Profiles tested directly (level 1, {SCALE} patients/year; healthy accept safe kidneys only) ===")
    print(f"  A share s of the unhealthy refuse every risky kidney (congested profile, s = 1); the")
    print(f"  others accept risky kidneys while their wait is below {cutoff} years and wait for a safe")
    print(f"  one afterwards (s = 0). Each sub-group is judged by small_group_deviation: a group of")
    print(f"  {100 * group_share:g}% of the patients like it plays the pooled Bellman best response, or the other")
    print(f"  sub-group's rule. Near the tipping point use a small group (--group-share 0.005): a 3% group")
    print(f"  of refusers can tip the list on its own.")
    for s in shares:
        p = rescale(load_config("configs/level1.yaml"), SCALE)
        unhealthy = p.patient_types[1]
        p.patient_types = [p.patient_types[0],
                           PatientType("refuse_risky", 0.5 * s, unhealthy.delta, unhealthy.nu),
                           PatientType("risky_early", 0.5 * (1 - s), unhealthy.delta, unhealthy.nu)]
        refuse, early = wait_cutoff_rule(1, p, 0.0), wait_cutoff_rule(2, p, cutoff)
        pols = [safe_only(0, p), refuse, early]
        mech = make_mechanism(p)
        runs = evaluate(p, mech, pols, EVAL_SEEDS)
        m = aggregate(runs)["mean"]
        discards = ", ".join(f"{run['discard_risky']:.2f}" for run in runs)
        print(f"\n  s = {s:.2f}: T_safe {m['wait_safe']:.2f}, risky discarded {100 * m['discard_risky']:.1f}% "
              f"(per world {discards}), welfare healthy {m['welfare_healthy']:.3f}")
        batch = environment_batch(p, mech, pols, ENV_SEEDS)
        for j, other in [(1, early), (2, refuse)]:
            t = p.patient_types[j]
            if t.share == 0:
                continue
            best = small_group_deviation(p, mech, pols, j, best_response(batch, j, p, pooled=True), EVAL_SEEDS, group_share)
            switch = small_group_deviation(p, mech, pols, j, other, EVAL_SEEDS, group_share)
            print(f"    {t.name:<13} welfare {m['welfare_' + t.name]:.3f}; small group gains: pooled best "
                  f"response {best['mean']:+.4f} +- {best['ci95']:.4f}, the other rule "
                  f"{switch['mean']:+.4f} +- {switch['ci95']:.4f}")
        hp = small_group_deviation(p, mech, pols, 0, best_response(batch, 0, p, pooled=True), EVAL_SEEDS, group_share)
        print(f"    {'healthy':<13} small group on pooled best response {hp['mean']:+.4f} +- {hp['ci95']:.4f}")
    print("""
  Compare with the learned rule (agents.py --level 1: welfare 0.801 healthy, 0.302 unhealthy at
  500/year, uncongested in every world): the congested profile is a robust equilibrium but worse for both types; the uncongested one
  with the safe route at long waits is worse for both types too, and a few refusers tip it.""")


if __name__ == "__main__":
    name = (f"scale{SCALE}_shares_" + "_".join(f"{s:g}" for s in args.shares)
            + (f"_group{args.group_share:g}" if args.group_share != 0.03 else "")
            + (f"_worlds{args.eval_worlds}" if args.eval_worlds != 5 else ""))
    with recorded_output() as out:
        pure_profiles(args.cutoff, args.shares, args.group_share)
    save_result(name, out.text())
