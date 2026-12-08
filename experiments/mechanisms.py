"""PRELIMINARY: allocation mechanisms compared at level 1, with patients who re-learn under each.

    python experiments/mechanisms.py                                    # all, 500 patients/year
    python experiments/mechanisms.py --mechanisms fcfs batch5 batch10 oracle fcfs_eps10
    python experiments/mechanisms.py --mechanisms predictor

Mechanisms (kidneysim/mechanisms/): fcfs; batch5 and batch10 (k patients asked per round, the
kidney deteriorates per round); oracle (screening that knows each patient's rule: an upper bound);
predictor (screening with a logistic model retrained after every round); fcfs_eps10 (control: FCFS
with expiry after 10 times more rounds, so as many patients can be asked as under batch k = 10).
For each mechanism the threshold learner (LearnedThreshold) re-learns from both starts, then:
regime over 10 frozen worlds, risky discarded, T_safe, T_risky, welfare per type, and the small
group test (a group like the type plays the Bellman best response). The best response pools all
types' offers where the mechanism ignores the type (fcfs, batch); under screening the order
depends on the type, so it uses the type's own offers. For the predictor: its held-out AUC and
accuracy next to the majority baseline. Output saved in results/mechanisms/ (output.save_result).
Preliminary: one scale, one learner, few worlds; read the differences as indications.
"""
import argparse
import sys
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import best_response
from kidneysim.training import train, evaluate
from kidneysim.output import recorded_output, save_result
from kidneysim.metrics import aggregate
from kidneysim.diagnostics import environment_batch, small_group_deviation

# name -> (mechanism, batch size, expiry factor, label)
MECHANISMS = {"fcfs": ("fcfs", 1, 1, "FCFS"),
              "batch5": ("batch", 5, 1, "batch k=5"),
              "batch10": ("batch", 10, 1, "batch k=10"),
              "oracle": ("oracle", 1, 1, "oracle screening"),
              "predictor": ("predictor", 1, 1, "predictor screening"),
              "fcfs_eps10": ("fcfs", 1, 10, "FCFS, eps x 10 (control)")}
STARTS = {"accept": "learned", "refuse": "learned_selective"}

parser = argparse.ArgumentParser()
parser.add_argument("--mechanisms", nargs="+", choices=list(MECHANISMS), default=list(MECHANISMS))
parser.add_argument("--start", choices=["accept", "refuse", "both"], default="both")
parser.add_argument("--scale", type=int, default=500, help="patients per year")
parser.add_argument("--group-share", type=float, default=0.03, help="size of the small test group")
args = parser.parse_args()
ENV_SEEDS = [2000, 2001, 2002, 2003]
EVAL_SEEDS = [0, 1, 2, 3, 4]
FROZEN = list(range(10))


def run(name, start):
    mechanism, k, factor, label = MECHANISMS[name]
    p = rescale(load_config("configs/level1.yaml"), args.scale)
    p.mechanism, p.batch_size, p.policy = mechanism, k, STARTS[start]
    p.expiry_rounds *= factor
    mech, pols = make_mechanism(p), make_policies(p)
    rounds = len(train(p, mech, pols, rounds=30, per_round=2))
    runs = evaluate(p, mech, pols, FROZEN)
    m = aggregate(runs)["mean"]
    discards = [run["discard_risky"] for run in runs]
    congested = np.array(discards) > 0.5
    regime = "congested" if congested.all() else ("bistable" if congested.any() else "uncongested")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    pooled = mechanism in ("fcfs", "batch")        # type-blind order: pooling is valid
    groups = [small_group_deviation(p, mech, pols, j, best_response(batch, j, p, pooled=pooled),
                                    EVAL_SEEDS, args.group_share) for j in range(2)]
    print(f"\n=== {label}, start {start} (PRELIMINARY) ===")
    print(f"    stopped after {rounds} rounds; regime {regime} (risky discarded in 10 worlds: "
          f"{', '.join(f'{x:.2f}' for x in discards)})")
    print(f"    T_safe {m['wait_safe']:.3f}  T_risky {m['wait_risky']:.3f}  risky discarded "
          f"{100 * m['discard_risky']:.1f}%  kappa of risky {m['kappa_risky']:.3f}  CIT {m['cit_all']:.1f} h  "
          f"welfare healthy {m['welfare_healthy']:.3f}, unhealthy {m['welfare_unhealthy']:.3f}")
    print(f"    small group on the {'pooled' if pooled else 'own-offer'} best response: healthy "
          f"{groups[0]['mean']:+.4f} +- {groups[0]['ci95']:.4f}, unhealthy {groups[1]['mean']:+.4f} +- "
          f"{groups[1]['ci95']:.4f}")
    quality = getattr(mech, "quality", {})
    for (j, risky), q in sorted(quality.items()):
        if "auc" in q:
            print(f"    predictor, {p.patient_types[j].name} x {'risky' if risky else 'safe'} kidneys: held-out AUC "
                  f"{q['auc']:.3f}, accuracy {q['accuracy']:.3f} vs majority {q['baseline']:.3f} "
                  f"({q['n']} offers, {100 * q['share_yes']:.1f}% accepted)")
        else:
            print(f"    predictor, {p.patient_types[j].name} x {'risky' if risky else 'safe'} kidneys: one class only "
                  f"({q['n']} offers, {100 * q['share_yes']:.1f}% accepted): constant prediction")
    if mechanism == "predictor":
        print("    caveat: the small test group is a type the predictor has no model for, so it is not "
              "screened (always offered first); its gain is biased upwards")
    return label, start, rounds, regime, m, groups


def main():
    starts = list(STARTS) if args.start == "both" else [args.start]
    print(f"PRELIMINARY comparison of mechanisms, level 1 ({args.scale} patients/year), threshold learner "
          f"re-learning under each mechanism; {len(FROZEN)} frozen evaluation worlds")
    rows = [run(name, start) for name in args.mechanisms for start in starts]
    print("\n=== summary (PRELIMINARY; small group: healthy / unhealthy) ===")
    print(f"{'mechanism':<27}{'start':<8}{'rounds':>6}  {'regime':<12}{'T_safe':>7}{'T_risky':>8}"
          f"{'risky disc.':>12}{'welfare':>16}{'small group':>20}")
    for label, start, rounds, regime, m, groups in rows:
        g = " / ".join(f"{x['mean']:+.3f}" for x in groups)
        print(f"{label:<27}{start:<8}{rounds:>6}  {regime:<12}{m['wait_safe']:>7.3f}{m['wait_risky']:>8.3f}"
              f"{100 * m['discard_risky']:>11.1f}%{m['welfare_healthy']:>9.3f} / {m['welfare_unhealthy']:.3f}{g:>20}")


if __name__ == "__main__":
    with recorded_output() as out:
        main()
    save_result("level1_" + "_".join(args.mechanisms) + (f"_scale{args.scale}" if args.scale != 500 else ""),
                out.text())
