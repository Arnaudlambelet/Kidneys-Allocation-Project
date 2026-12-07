"""Level 0: bandit agents (Hedge with replayed rewards, EXP3 with bandit feedback), from
"accept every risky kidney" and from "refuse every risky kidney".

    python experiments/bandit_level0.py              # about 10 min, 500 patients/year
    python experiments/bandit_level0.py --detection  # from "refuse", no early stopping, 40 rounds,
                                                     # 500 and 2000 patients/year (about 1 hour)
    python experiments/bandit_level0.py --scale-check 2000   # threshold, qlearning and bandit at
                                                     # another scale, both starts (about 40 min)

One bandit per type; arm X = accept a risky kidney iff wait < X (kidneysim/policies/bandit.py).
Each round prints the most likely arm of each type and what it produces. Then, for the final
profile: outcomes next to the fixed equilibrium-1 rules, the most likely arm and the
time-averaged mixed strategy, how many replayed samples each arm gets per round, the
cumulative regret, the step-8 checks (one-patient gain, on-path agreement with Bellman) and the
reference test (a small group plays the pooled Bellman best response). Then each bandit next to
the threshold learner from the same start (paired). Regret curves: results/bandit_level0_regret.png.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import best_response, offer_data
from kidneysim.training import train, evaluate
from kidneysim.output import make_tables
from kidneysim.metrics import summarize, aggregate, compare
from kidneysim.diagnostics import (environment_batch, small_group_deviation, model_gain, probe_grid,
                                   path_weights, agreement, accept_intervals)
from kidneysim.theory import level0_fluid_values

SCALE = 500
ENV_SEEDS = [2000, 2001, 2002, 2003]
EVAL_SEEDS = [0, 1, 2, 3, 4]
NAMES = ["healthy", "unhealthy"]
OUTCOMES = ["wait_safe", "wait_risky", "discard_risky", "welfare_healthy", "welfare_unhealthy"]
STARTS = {"bandit": "accept every risky kidney", "bandit_selective": "refuse every risky kidney"}


def setup(policy, algorithm=None):
    p = rescale(load_config("configs/level0.yaml"), SCALE)
    p.policy, p.explorers = policy, 0.05
    if algorithm:
        p.bandit_algorithm = algorithm
    return p, make_mechanism(p), make_policies(p)


def run(policy, algorithm):
    p, mech, pols = setup(policy, algorithm)
    print(f"\n=== {algorithm}, start: {STARTS[policy]} ===")
    print(f"{'round':>5}  {'healthy: best arm (p)':<24}{'unhealthy: best arm (p)':<26}{'T_risky':>8}"
          f"{'risky discarded':>17}{'fewest replayed samples':>25}")

    def on_round(r, batch, policies):
        m = aggregate([summarize(make_tables(raw, inst, p), p) for inst, raw in batch])["mean"]
        best = [f"{b.arms[b.best_arm()]:g} ({b.weights()[b.best_arm()]:.2f})" for b in policies]
        fewest = min(int(b.history["samples"][-1].min()) for b in policies)
        print(f"{r + 1:>5}  {best[0]:<24}{best[1]:<26}{m['wait_risky']:>8.2f}"
              f"{100 * m['discard_risky']:>16.1f}%{fewest:>25}")

    rounds = len(train(p, mech, pols, rounds=30, per_round=2, on_round=on_round))
    summaries = evaluate(p, mech, pols, EVAL_SEEDS)
    m = aggregate(summaries)["mean"]
    print(f"  stopped after {rounds} rounds; eval (most likely arm): T_safe {m['wait_safe']:.3f}, "
          f"T_risky {m['wait_risky']:.3f}, risky discarded {100 * m['discard_risky']:.1f}%, welfare "
          f"{m['welfare_healthy']:.3f} / {m['welfare_unhealthy']:.3f}")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    gains = model_gain(p, mech, pols, EVAL_SEEDS)
    for j, name in enumerate(NAMES):
        b = pols[j]
        group = small_group_deviation(p, mech, pols, j, best_response(batch, j, p, pooled=True), EVAL_SEEDS)
        grid = probe_grid(p, j)
        weights, _ = path_weights(offer_data(batch, j, p), grid)
        agree = agreement(b, best_response(batch, j, p), grid, weights)
        one = gains.loc[f"value_{name}"]
        regret = b.regret()
        marks = [r for r in (1, 2, 4, 8, 16) if r <= len(regret)] + [len(regret)]
        print(f"  {name:<10} most likely arm {b.arms[b.best_arm()]:g}; time-averaged strategy over arms "
              f"{b.arms.tolist()}: {np.round(b.average_strategy(), 2).tolist()}")
        print(f"  {'':<10} replayed samples per arm per round (mean): "
              f"{np.mean(b.history['samples'], axis=0).astype(int).tolist()}")
        print(f"  {'':<10} cumulative regret after rounds {marks}: {[round(float(regret[r - 1]), 3) for r in marks]}")
        print(f"  {'':<10} one-patient gain {one['mean']:+.4f} +- {one['ci95']:.4f}, small group on pooled "
              f"best response {group['mean']:+.4f} +- {group['ci95']:.4f}, on-path agreement "
              f"{agree['on_path']:.1%}")
    return summaries, pols


def detection(scale, rounds=40, per_round=2):
    """From "refuse every risky kidney", without early stopping: per-arm replayed reward of the
    unhealthy with 95% CI, and each arm's paired difference with "never" (same trajectories), at
    rounds 1, 8 and the last. Is any arm significantly better than refusing?"""
    p = rescale(load_config("configs/level0.yaml"), scale)
    p.policy, p.explorers = "bandit_selective", 0.05
    mech, pols = make_mechanism(p), make_policies(p)
    print(f"\n=== hedge from 'refuse every risky kidney', {scale} patients/year, {rounds} rounds, "
          f"{per_round} world(s) per round, no early stopping ===")
    train(p, mech, pols, rounds=rounds, per_round=per_round, patience=rounds + 1, min_rounds=rounds)
    b = pols[1]
    h = {k: np.array(v) for k, v in b.history.items()}
    for r in sorted({1, 8, rounds}):
        print(f"  unhealthy, round {r}: probabilities {np.round(h['played'][r - 1], 3).tolist()}")
        print(f"    {'arm':>5}{'samples':>9}{'replayed reward':>22}{'minus never (paired)':>26}")
        for a, x in enumerate(b.arms):
            d, de = h["versus_never"][r - 1][a], h["versus_never_error"][r - 1][a]
            flag = "  *" if abs(d) > 1.96 * de else ""
            print(f"    {x:>5g}{h['samples'][r - 1][a]:>9}{h['estimates'][r - 1][a]:>12.4f} +- "
                  f"{1.96 * h['standard_error'][r - 1][a]:.4f}{d:>+15.4f} +- {1.96 * de:.4f}{flag}")
    # over all rounds: the mean paired difference, rounds as replications
    diffs = h["versus_never"]
    mean, half = diffs.mean(axis=0), 1.96 * diffs.std(axis=0, ddof=1) / np.sqrt(len(diffs))
    print("  over all rounds, arm minus never (mean +- 95% CI over rounds): " +
          ", ".join(f"{x:g}: {m:+.4f} +- {e:.4f}" for x, m, e in zip(b.arms, mean, half)))
    m = aggregate(evaluate(p, mech, pols, EVAL_SEEDS))["mean"]
    print(f"  after {rounds} rounds: most likely arms {pols[0].arms[pols[0].best_arm()]:g} / "
          f"{b.arms[b.best_arm()]:g}; eval risky discarded {100 * m['discard_risky']:.1f}%, welfare "
          f"{m['welfare_healthy']:.3f} / {m['welfare_unhealthy']:.3f}  (* = paired difference significant at 95%)")


def scale_check(scale):
    """Threshold, qlearning and bandit (Hedge) at another scale, from both starts: what they
    learn, the outcomes on 5 evaluation worlds next to the fixed equilibrium-1 rules, and the
    reference test (small group on the pooled Bellman best response, 1 environment world:
    the offers log is 16 times larger at 2000/year). One world per round (as many patients
    as 4 worlds at 500/year)."""
    p = rescale(load_config("configs/level0_eq1.yaml"), scale)
    ref = aggregate(evaluate(p, make_mechanism(p), make_policies(p), EVAL_SEEDS))["mean"]
    fluid = level0_fluid_values(p)["eq1"]
    print(f"\n=== level 0 at {scale} patients/year ===")
    print(f"  fixed equilibrium-1 rules: T_safe {ref['wait_safe']:.3f}, T_risky {ref['wait_risky']:.3f}, "
          f"risky discarded {100 * ref['discard_risky']:.1f}%, welfare {ref['welfare_healthy']:.3f} / "
          f"{ref['welfare_unhealthy']:.3f} (fluid limit {fluid['wait_safe']:.3f}, {fluid['wait_risky']:.3f}, "
          f"0%, {fluid['welfare_healthy']:.3f} / {fluid['welfare_unhealthy']:.3f})")
    learners = [("threshold", "learned", "learned_selective"), ("qlearning", "qlearning", "qlearning_selective"),
                ("bandit", "bandit", "bandit_selective")]
    for name, accept, refuse in learners:
        for start, policy in [("accept", accept), ("refuse", refuse)]:
            p = rescale(load_config("configs/level0.yaml"), scale)
            p.policy, p.explorers = policy, (0.05 if name == "bandit" else 0.0)
            mech, pols = make_mechanism(p), make_policies(p)
            rounds = len(train(p, mech, pols, rounds=30, per_round=1))
            m = aggregate(evaluate(p, mech, pols, EVAL_SEEDS))["mean"]
            if name == "bandit":
                rules = [f"arm {b.arms[b.best_arm()]:g}" for b in pols]
            else:
                rules = [accept_intervals(pols[j], probe_grid(p, j)) for j in range(2)]
            batch = environment_batch(p, mech, pols, [2000])
            groups = [small_group_deviation(p, mech, pols, j, best_response(batch, j, p, pooled=True), EVAL_SEEDS)
                      for j in range(2)]
            print(f"  {name:<9} start {start:<6} rounds {rounds:>2}: risky accepted by healthy: {rules[0]}, "
                  f"unhealthy: {rules[1]}")
            print(f"  {'':<26}T_safe {m['wait_safe']:.3f}, T_risky {m['wait_risky']:.3f}, risky discarded "
                  f"{100 * m['discard_risky']:.1f}%, welfare {m['welfare_healthy']:.3f} / "
                  f"{m['welfare_unhealthy']:.3f}; small group on pooled best response "
                  f"{groups[0]['mean']:+.4f} +- {groups[0]['ci95']:.4f} / {groups[1]['mean']:+.4f} +- "
                  f"{groups[1]['ci95']:.4f}")


if __name__ == "__main__" and "--scale-check" in sys.argv:
    scale_check(int(sys.argv[sys.argv.index("--scale-check") + 1]))
    sys.exit()

if __name__ == "__main__" and "--detection" in sys.argv:
    detection(500)
    detection(2000, per_round=1)
    sys.exit()

if __name__ == "__main__":
    fluid = level0_fluid_values(load_config("configs/level0.yaml"))["eq1"]
    print(f"Fixed equilibrium-1 rules: T_safe 1.530, T_risky 0.589, welfare 0.801 / 0.450 at {SCALE}/year "
          f"(fluid limit {fluid['wait_safe']:.3f}, {fluid['wait_risky']:.3f}, {fluid['welfare_healthy']:.3f} / "
          f"{fluid['welfare_unhealthy']:.3f}); theory threshold of the unhealthy 0.47 years.")
    results = {}
    for algorithm in ["hedge", "exp3"]:
        for policy in STARTS:
            results[(algorithm, policy)] = run(policy, algorithm)

    print("\n=== bandit - threshold learner, same start, same evaluation worlds (paired, 95% CI) ===")
    for policy, learned in [("bandit", "learned"), ("bandit_selective", "learned_selective")]:
        p, mech, pols = setup(learned)
        train(p, mech, pols, rounds=30, per_round=2)
        base = evaluate(p, mech, pols, EVAL_SEEDS)
        for algorithm in ["hedge", "exp3"]:
            d = compare(base, results[(algorithm, policy)][0])
            print(f"  {algorithm:<6} start {STARTS[policy]:<26}: " +
                  ", ".join(f"{q} {d.loc[q, 'mean']:+.3f} +- {d.loc[q, 'ci95']:.3f}" for q in OUTCOMES))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for (algorithm, policy), (_, pols) in results.items():
        for j, ax in enumerate(axes):
            ax.plot(np.arange(1, len(pols[j].regret()) + 1), pols[j].regret(), "-o", ms=3,
                    label=f"{algorithm}, start {'accept' if policy == 'bandit' else 'refuse'}")
    for j, ax in enumerate(axes):
        ax.set(title=f"{NAMES[j]} patients", xlabel="round", ylabel="cumulative regret" if j == 0 else "")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("results/bandit_level0_regret.png", dpi=200)
    print("\nregret curves saved to results/bandit_level0_regret.png")
