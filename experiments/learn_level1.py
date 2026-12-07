"""Level 1 (deterioration): do learning patients reach an equilibrium, and does it follow Segura?

    python experiments/learn_level1.py             # everything, about 35 min
    python experiments/learn_level1.py --part 4    # one part (1 to 4)
    python experiments/learn_level1.py --part 1 --scale 2000   # part 1 at another scale

1. AJQ Example 1 with deterioration (configs/level1.yaml), FCFS. Both learners (threshold and
   qlearning), from "accept every risky kidney" and from "refuse every risky kidney",
   without explorers and with explorers (5% at the start, x 0.8 per round; they follow the rule
   until the usual acceptance wait, then accept only fresh safe kidneys). For each final profile:
     - outcomes on 5 evaluation worlds;
     - the reference equilibrium test: a small group (3%) of patients identical to a type plays
       the Bellman best response, pooled over types or from the type's own offers
       (diagnostics.small_group_deviation); at an equilibrium neither gains;
     - the d-boundary (most declined risky kidney still accepted) at a few waits, next to
       the pooled Bellman best response.
   With explorers, training prints every round: the list can flip between an uncongested and a
   congested regime, and the same frozen rule can tip some worlds and not others.
   Then the two learners compared on the same worlds (paired).
2. Segura's Proposition 2 in the world with risky kidneys only (configs/level1_risky_only.yaml):
   (a) sicker patients accept more declined kidneys; (b) nu does not change the boundary;
   (c) where patients accept, next to theory.stopping_position on the measured list.
3. Is the flipping between regimes a learning artefact? Fictitious play (values averaged over
   rounds), 2000 patients/year, and a check that explorers are off when evaluating.
4. Profiles tested directly: a share s of the unhealthy refuse every risky kidney (congested),
   the others accept them early and wait for a safe kidney later (uncongested); s from 0 to 1.
"""
import sys
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, rescale, PatientType
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.bellman import best_response
from kidneysim.policies.fixed import safe_only
from kidneysim.policies.threshold import LearnedThreshold
from kidneysim.training import train, evaluate
from kidneysim.output import make_tables
from kidneysim.metrics import summarize, aggregate, compare
from kidneysim.diagnostics import (environment_batch, small_group_deviation, probe_grid,
                                   acceptance_boundary, patients_per_bin)
from kidneysim.theory import stopping_position

# --scale N: another scale (part 1). Above 500/year: one world per round and one environment
# world for Bellman (the offers log grows with the scale)
SCALE = int(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 500
PER_ROUND = 2 if SCALE <= 500 else 1
ENV_SEEDS = [2000, 2001, 2002, 2003] if SCALE <= 500 else [2000]
EVAL_SEEDS = [0, 1, 2, 3, 4]
WAITS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
OUTCOMES = ["wait_safe", "wait_risky", "discard_risky", "kappa_risky", "welfare_healthy",
            "welfare_unhealthy"]
LEARNERS = {"learned": "threshold, start accept", "learned_selective": "threshold, start refuse",
            "qlearning": "qlearning, start accept", "qlearning_selective": "qlearning, start refuse"}


def boundary_at(policy, params, j, waits):
    """Most declined risky kidney the policy accepts at each wait (-1 = refuses even fresh)."""
    grid = probe_grid(params, j, waits=np.asarray(waits) + 0.025,
                      d=np.arange(0, params.expiry_rounds + 1, 2))
    return acceptance_boundary(policy, grid)["risky"].values


def learn(config, policy, explorers, quiet=True, scale=SCALE, averaging=False, rounds=30):
    """Train one profile, return (params, mechanism, policies, rounds used).
    averaging=True: fictitious play, the learned values are the average of every round's
    estimate (step 1 / (round + 1)), and all `rounds` rounds run."""
    p = rescale(load_config(config), scale) if config.endswith("level1.yaml") else load_config(config)
    p.policy, p.explorers = policy, explorers

    def on_round(r, batch, policies):
        m = aggregate([summarize(make_tables(raw, inst, p), p) for inst, raw in batch])["mean"]
        print(f"    round {r + 1:>2}  T_safe {m['wait_safe']:5.2f}  T_risky {m['wait_risky']:5.2f}  "
              f"risky discarded {100 * m['discard_risky']:5.1f}%  risky kidneys to unhealthy "
              f"{100 * m['risky_to_unhealthy']:5.1f}%")
        if averaging:
            for pol in policies:
                pol.step = 1 / (r + 2)            # the next update weighs round r + 2 as 1 / (r + 2)

    mech, pols = make_mechanism(p), make_policies(p)
    patience = rounds if averaging else 3     # averaging always settles: run every round
    history = train(p, mech, pols, rounds=rounds, per_round=PER_ROUND, patience=patience, min_rounds=8,
                    on_round=None if quiet and not averaging else on_round)
    return p, mech, pols, len(history)


def judge(p, mech, pols):
    """Outcomes, small-group deviations and boundaries of a trained profile; prints a block."""
    summaries = evaluate(p, mech, pols, EVAL_SEEDS)
    m = aggregate(summaries)["mean"]
    print(f"    T_safe {m['wait_safe']:.3f}  T_risky {m['wait_risky']:.3f}  risky discarded "
          f"{100 * m['discard_risky']:.1f}%  kappa of risky {m['kappa_risky']:.3f}  welfare "
          f"healthy {m['welfare_healthy']:.3f}, unhealthy {m['welfare_unhealthy']:.3f}")
    discards = ", ".join(f"{run['discard_risky']:.2f}" for run in summaries)
    print(f"    risky discarded in each evaluation world: {discards}")
    batch = environment_batch(p, mech, pols, ENV_SEEDS)
    for j, t in enumerate(p.patient_types):
        pooled = best_response(batch, j, p, pooled=True)
        own = small_group_deviation(p, mech, pols, j, best_response(batch, j, p), EVAL_SEEDS)
        gain = small_group_deviation(p, mech, pols, j, pooled, EVAL_SEEDS)
        print(f"    {t.name:<10} small group plays the best response: pooled {gain['mean']:+.4f} "
              f"+- {gain['ci95']:.4f}, own offers {own['mean']:+.4f} +- {own['ci95']:.4f}")
        print(f"    {'':<10} d-boundary at waits {WAITS}: learned {boundary_at(pols[j], p, j, WAITS)}, "
              f"pooled Bellman {boundary_at(pooled, p, j, WAITS)}")
    return summaries


def level1_profiles():
    print(f"=== 1. AJQ Example 1 with deterioration (level1.yaml, {SCALE} patients/year) ===")
    runs = {}
    for explorers in [0.0, 0.05]:
        for policy, label in LEARNERS.items():
            print(f"\n  {label}, explorers {100 * explorers:.0f}%")
            p, mech, pols, rounds = learn("configs/level1.yaml", policy, explorers,
                                          quiet=explorers == 0)
            print(f"    {'did not converge within' if rounds == 30 else 'converged after'} {rounds} rounds")
            runs[(explorers, policy)] = (judge(p, mech, pols), rounds)
            if explorers > 0:
                frozen_rule_per_world(p, mech, pols)
    print("""
  Interpretation. Without explorers, and with explorers who only explore late, the learned rule is
  not an equilibrium: a small group of unhealthy patients waiting for a fresh safe kidney gains about
  +0.15. But if all the unhealthy learned that, the list would move to the profiles of part 4: the
  fragile uncongested one at best, the congested one at worst, both worse for BOTH types than the
  learned profile. The learned rule is a Pareto-better non-equilibrium: a social dilemma, Segura's
  decline externality (each patient's wait lengthens everybody's). Explorers who refuse risky kidneys
  early reveal the safe route but tip the list into congestion.""")
    print("\n  qlearning - threshold, same start, same evaluation worlds (paired, 95% CI):")
    for explorers in [0.0, 0.05]:
        for start in ["", "_selective"]:
            (a, ra), (b, rb) = runs[(explorers, "learned" + start)], runs[(explorers, "qlearning" + start)]
            d = compare(a, b)
            print(f"    explorers {100 * explorers:.0f}%, start {'refuse' if start else 'accept'}: rounds "
                  f"{ra} vs {rb}; " + ", ".join(f"{q} {d.loc[q, 'mean']:+.3f} +- {d.loc[q, 'ci95']:.3f}"
                                               for q in OUTCOMES))


def risky_only_world():
    print("\n=== 2. Segura's Proposition 2, risky kidneys only (level1_risky_only.yaml) ===")
    worlds = {"(a) delta 0.3 vs 1.0, nu 0.6": [(0.3, 0.6), (1.0, 0.6)],
              "(b) nu 0.4 vs 0.8, delta 0.5": [(0.5, 0.4), (0.5, 0.8)]}
    for title, (a, b) in worlds.items():
        print(f"\n  {title}")
        for policy in ["learned", "qlearning"]:
            p = load_config("configs/level1_risky_only.yaml")
            p.policy = policy
            (p.patient_types[1].delta, p.patient_types[1].nu), (p.patient_types[2].delta,
                                                                p.patient_types[2].nu) = a, b
            mech, pols = make_mechanism(p), make_policies(p)
            train(p, mech, pols, rounds=20, per_round=2)
            batch = environment_batch(p, mech, pols, ENV_SEEDS)
            per_bin = patients_per_bin(batch, p)
            waits = [0.1, 0.2, 0.4, 0.6]
            for j in (1, 2):
                t = p.patient_types[j]
                pooled = best_response(batch, j, p, pooled=True)
                # Segura's deterministic path: a kidney reaching wait t was declined by the
                # patients ahead of t; Bellman accepts there once that number is <= its boundary
                ahead = np.cumsum(per_bin[::-1])[::-1][:40]
                accepts = np.flatnonzero(ahead <= boundary_at(pooled, p, j, np.arange(40) * 0.05))
                where = (f"from wait {0.05 * accepts[0]:.2f}" if len(accepts) else
                         "never before 2 years (kidneys reach this type only when the list is shorter than usual)")
                rule = stopping_position(per_bin, 0.05, p.eta, t.delta, p.expiry_rounds)
                print(f"    {policy:<9} {t.name}: delta {t.delta}, nu {t.nu}: d-boundary at waits {waits}: "
                      f"learned {boundary_at(pols[j], p, j, waits)}, pooled Bellman "
                      f"{boundary_at(pooled, p, j, waits)}\n{'':<16}on the mean number of patients ahead, Bellman accepts "
                      f"{where}; Segura's position {rule:.2f}")
    print("\n  Segura's position assumes a deterministic list and an offer at every instant; here")
    print("  offers are random and discrete, kidneys only reach waits with fewer than eps patients")
    print("  ahead, and the density of the list jumps where a type leaves it.")


def frozen_rule_per_world(p, mech, pols, seeds=range(10)):
    """Print what the frozen rule does in each of 10 evaluation worlds."""
    runs = evaluate(p, mech, pols, list(seeds))
    discards = ", ".join(f"{run['discard_risky']:.2f}" for run in runs)
    print(f"    frozen rule, risky discarded per world: {discards}")
    return runs


def flipping():
    print("\n=== 3. Is the flipping a learning artefact or a property of the world? (5% explorers) ===")
    print("\n  (a) fictitious play: values averaged over all rounds (step 1 / (round + 1)), 40 rounds")
    for policy in ["learned", "qlearning"]:
        print(f"\n  {LEARNERS[policy]}")
        p, mech, pols, _ = learn("configs/level1.yaml", policy, 0.05, averaging=True, rounds=40)
        runs = frozen_rule_per_world(p, mech, pols)
        # (c) explorers act only in train mode: the same rule without explorers gives the same worlds
        for pol in pols:
            pol.explorers = 0.0
        same = all(a == b or (np.isnan(a) and np.isnan(b))
                   for x, y in zip(runs, evaluate(p, mech, pols, list(range(10)))) for a, b in
                   zip(x.values(), y.values()))
        print(f"    (c) evaluation with explorers set to 0 gives identical outputs: {same}")
    print("\n  (b) 2000 patients/year, threshold (qlearning needs the offers log: too large here)")
    p, mech, pols, rounds = learn("configs/level1.yaml", "learned", 0.05, quiet=False, scale=2000)
    print(f"    {'did not converge within' if rounds == 30 else 'converged after'} {rounds} rounds")
    frozen_rule_per_world(p, mech, pols)


def wait_cutoff_rule(j, p, cutoff):
    """Fixed rule for type j: accept any risky kidney while wait < cutoff, then only fresh safe
    kidneys (a LearnedThreshold whose values are frozen at 0 before the cutoff, 1 after)."""
    rule = LearnedThreshold(j, p)
    rule.V = np.where(rule.bins < cutoff, 0.0, 1.0)
    return rule


def pure_profiles(cutoff=0.8, shares=(0.0, 0.25, 0.5, 0.75, 1.0)):
    print("\n=== 4. Profiles tested directly (healthy accept safe kidneys only) ===")
    print(f"  A share s of the unhealthy refuse every risky kidney (congested profile, s = 1); the")
    print(f"  others accept risky kidneys while their wait is below {cutoff} years and wait for a safe")
    print(f"  one afterwards (s = 0). Each sub-group is judged by small_group_deviation: a 3% group")
    print(f"  like it plays the pooled Bellman best response, or the other sub-group's rule.")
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
            best = small_group_deviation(p, mech, pols, j, best_response(batch, j, p, pooled=True), EVAL_SEEDS)
            switch = small_group_deviation(p, mech, pols, j, other, EVAL_SEEDS)
            print(f"    {t.name:<13} welfare {m['welfare_' + t.name]:.3f}; small group gains: pooled best "
                  f"response {best['mean']:+.4f} +- {best['ci95']:.4f}, the other rule "
                  f"{switch['mean']:+.4f} +- {switch['ci95']:.4f}")
        hp = small_group_deviation(p, mech, pols, 0, best_response(batch, 0, p, pooled=True), EVAL_SEEDS)
        print(f"    {'healthy':<13} small group on pooled best response {hp['mean']:+.4f} +- {hp['ci95']:.4f}")
    print("""
  Compare with part 1 (learned rule: welfare 0.801 healthy, 0.302 unhealthy, uncongested in every
  world): the congested profile is a robust equilibrium but worse for both types; the uncongested one
  with the safe route at long waits is worse for both types too, and a few refusers tip it.""")


if __name__ == "__main__":
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
    if part in ("1", "all"):
        level1_profiles()
    if part in ("2", "all"):
        risky_only_world()
    if part in ("3", "all"):
        flipping()
    if part in ("4", "all"):
        pure_profiles()
