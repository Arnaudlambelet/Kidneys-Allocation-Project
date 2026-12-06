"""Screening mechanisms vs FCFS and batch offers, with Q-learning patients.

    python experiments/screening.py              # level 1 then level 0 (about 45 minutes)
    python experiments/screening.py --level 1    # one level only

Goal: fewer discarded kidneys and shorter waits. Every mechanism is trained from both
starting points ("accept everything", "very selective": the start that falls into the
100%-discard trap under FCFS at level 1), then evaluated frozen on the same 3 worlds.
Mechanisms: FCFS (US), batch k = 10 (Swiss), oracle (version A, upper bound: knows each
patient's rule), predictor (version B: a classifier learns who accepts).
Saves the report to results/screening.txt.
"""
import argparse
import sys
import time
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train
from kidneysim import diagnostics as dg, metrics

LINES = []
# (label, mechanism, batch size k, screening threshold)
MECHANISMS = [("FCFS", "fcfs", 1, 0.5), ("batch k=10", "batch", 10, 0.5), ("oracle (A)", "oracle", 1, 0.5),
              ("predictor (B)", "predictor", 1, 0.5), ("batch5 + ML t0.3", "predictor", 5, 0.3)]


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def level_params(level):
    if level == 1:
        p = load_config("configs/level1.yaml")                  # eps 0.46, eta 1 (per mass)
    else:
        p = load_config("configs/level0.yaml")                  # eps 0.46, no deterioration
    p.horizon, p.warmup = 40.0, 20.0
    return p


def run(level, label, mechanism, k, threshold, start, noise):
    p = level_params(level)
    p.mechanism, p.batch_size, p.policy = mechanism, k, start
    p.screen_threshold, p.decision_noise = threshold, noise
    pols = make_policies(p)
    mech = make_mechanism(p, pols)
    t0 = time.time()
    history = train(p, mech, pols, rounds=30, per_round=2)
    rows, _, batch = dg.deviation_test(p, mech, pols, seeds=(0, 1, 2), simulate_gain=False)
    mean = lambda f: float(np.mean([f(i, r) for i, r in batch]))
    out = {"welfare_h": rows[0]["welfare"], "welfare_u": rows[1]["welfare"],
           "discard": mean(lambda i, r: metrics.discard_rate(i, r, p)),
           "wait": mean(lambda i, r: metrics.mean_wait(i, r, p)),
           "quality": mean(lambda i, r: metrics.mean_kappa(i, r, p, risky=True)),
           "gain_u": rows[1]["model_gain"], "rounds": len(history), "time": time.time() - t0}
    say(f"   {label:<17}{start.replace('qlearning', 'Q') or 'Q':<14}{out['rounds']:>4}{out['time']:>6.0f}s"
        f"{out['welfare_h']:>9.3f} / {out['welfare_u']:.3f}{100 * out['discard']:>9.1f}%{out['wait']:>8.2f} y"
        f"{out['quality']:>9.2f}{out['gain_u']:>11.4f}")
    if hasattr(mech, "quality") and mech.quality:
        for (j, risky), q in sorted(mech.quality.items()):
            if "auc" in q:
                say(f"      classifier, {p.patient_types[j].name} x {'risky' if risky else 'safe'}: "
                    f"accuracy {q['accuracy']:.3f} (majority {q['baseline']:.3f}), AUC {q['auc']:.3f}, n = {q['n']}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, choices=[0, 1], default=None)
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0],
                        help="sd of the utility shock in patients' decisions (several = one table each)")
    parser.add_argument("--selective-only", action="store_true",
                        help="only the hard start (the FCFS trap); both starts gave the same results")
    parser.add_argument("--out", default="results/screening.txt")
    args = parser.parse_args()
    starts = ("qlearning_selective",) if args.selective_only else ("qlearning", "qlearning_selective")
    for level in ([args.level] if args.level is not None else [1, 0]):
        for noise in args.noise:
            say(f"\nLevel {level} (eps = 0.46" + (", eta = 1" if level == 1 else ", no deterioration")
                + f"), decision noise sd = {noise}, Q-learning patients, 3 evaluation worlds")
            say(f"   {'mechanism':<17}{'start':<14}{'rds':>4}{'time':>7}{'welfare h / u':>17}"
                f"{'risky disc.':>11}{'wait':>9}{'quality':>9}{'gain u':>11}")
            for label, mechanism, k, threshold in MECHANISMS:
                for start in starts:
                    run(level, label, mechanism, k, threshold, start, noise)
    with open(args.out, "w") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
