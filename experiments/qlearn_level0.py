"""Level 0: Q-learning patients, compared with LearnedThreshold and the Bellman best response.

    python experiments/qlearn_level0.py        # 500 patients/year (about 2 min)

Both patient types learn with Q-learning (kidneysim/policies/qlearning.py), from
"accept every risky kidney" and from "refuse every risky kidney". Each round prints what
patients do and what it produces. Then, for the final policies:
  - W(t) = Q(decline) next to Bellman's V*(t) in the environment they create
  - on-path agreement with Bellman, gain of deviating (one patient and whole type)
  - outcomes on 5 evaluation worlds, paired against LearnedThreshold
Q-learning reads the offers log, so it runs at 500 patients/year (memory).
"""
import argparse
import sys
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import best_response, offer_data
from kidneysim.training import train, evaluate
from kidneysim.output import make_tables
from kidneysim.metrics import summarize, aggregate, compare
from kidneysim.diagnostics import (environment_batch, deviation_test, model_gain, probe_grid,
                                   path_weights, agreement, compare_values, accept_intervals)

ENV_SEEDS = [2000, 2001, 2002, 2003]
EVAL_SEEDS = [0, 1, 2, 3, 4]
OUTCOMES = ["wait_safe", "wait_risky", "discard_risky", "welfare_healthy", "welfare_unhealthy"]

parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=int, default=500, help="patients per year")
SCALE = parser.parse_args().scale


def setup(policy):
    p = rescale(load_config("configs/level0.yaml"), SCALE)
    p.policy = policy
    return p, make_mechanism(p), make_policies(p)


def learn(policy, label):
    p, mech, pols = setup(policy)
    print(f"\n=== {label} ({SCALE} patients/year) ===")
    print(f"{'round':>5}  {'healthy accepts risky':<24}{'unhealthy accepts risky':<26}"
          f"{'T_safe':>7}{'T_risky':>9}{'risky discarded':>17}")

    def on_round(r, batch, policies):
        m = aggregate([summarize(make_tables(raw, inst, p), p) for inst, raw in batch])["mean"]
        h, u = [accept_intervals(policies[j], probe_grid(p, j)) for j in range(2)]
        print(f"{r + 1:>5}  {h:<24}{u:<26}{m['wait_safe']:>7.2f}{m['wait_risky']:>9.2f}"
              f"{100 * m['discard_risky']:>16.1f}%")

    train(p, mech, pols, rounds=30, per_round=2, on_round=on_round)
    return p, mech, pols


def check(p, mech, pols, label):
    """Bellman comparison and deviation gains of the final policies."""
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    gains = model_gain(p, mech, pols, EVAL_SEEDS)
    print(f"\n--- {label}: against the Bellman best response ---")
    for j, t in enumerate(p.patient_types):
        br = best_response(batch, j, p)
        grid = probe_grid(p, j)
        weights, _ = path_weights(offer_data(batch, j, p), grid)
        agree = agreement(pols[j], br, grid, weights)
        one = gains.loc[f"value_{t.name}"]
        whole = deviation_test(p, mech, pols, j, br, EVAL_SEEDS).loc[f"welfare_{t.name}"]
        table, gap = compare_values(pols[j].W, br.V)
        print(f"{t.name}: on-path agreement {agree['on_path']:.1%} (uniform {agree['uniform']:.1%}), "
              f"gain one patient {one['mean']:+.4f} +- {one['ci95']:.4f}, "
              f"whole type {whole['mean']:+.4f} +- {whole['ci95']:.4f}")
        print(f"  W(t) = Q(decline) (a) vs Bellman V*(t) (b), mean |diff| on [0, 2) = {gap:.4f}")
        print(table.rename(columns={"a": "W (Q-learning)", "b": "V* (Bellman)"})
              .round(3).to_string(index=False))


if __name__ == "__main__":
    results = {}
    for policy, label in [("qlearning", "Q-learning, start: accept every risky kidney"),
                          ("qlearning_selective", "Q-learning, start: refuse every risky kidney")]:
        p, mech, pols = learn(policy, label)
        check(p, mech, pols, label)
        results[label] = (p, mech, pols)

    # outcomes against LearnedThreshold, on the same evaluation worlds (paired)
    p, mech, learned = setup("learned")
    train(p, mech, learned, rounds=30, per_round=2)
    base = evaluate(p, mech, learned, EVAL_SEEDS)
    print(f"\n=== outcomes on {len(EVAL_SEEDS)} evaluation worlds (frozen policies) ===")
    print(f"{'measure':<20}{'LearnedThreshold':>18}" +
          "".join(f"{'Q, ' + lab.split(': ')[1][:6] + ' start':>22}{'Q - LT':>18}" for lab in results))
    q_runs = {lab: evaluate(pp, mm, pols, EVAL_SEEDS) for lab, (pp, mm, pols) in results.items()}
    lt = aggregate(base)
    for q in OUTCOMES:
        line = f"{q:<20}{lt.loc[q, 'mean']:>18.3f}"
        for lab, runs in q_runs.items():
            d = compare(base, runs).loc[q]
            line += f"{aggregate(runs).loc[q, 'mean']:>22.3f}{d['mean']:>+11.4f} +- {d['ci95']:.4f}"
        print(line)
    print("AJQ eq. 1 (large scale): healthy never, unhealthy accept; T_safe 1.49, T_risky 0.45, "
          "risky discarded 0%")
