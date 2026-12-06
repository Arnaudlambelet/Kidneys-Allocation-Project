"""Bellman (benchmark), Q-learning and LearnedThreshold, compared (CLAUDE.md steps 8-9).

    python experiments/bellman_qlearning.py            # about 30 minutes
    python experiments/bellman_qlearning.py --quick    # parts A and B only, a few minutes

A. Bellman as a benchmark, level 0, fixed rules:
   at AJQ's equilibrium 1 the best response must match the theory (healthy never accept a
   risky kidney; unhealthy accept one while wait < T_safe - ln(1/nu)/delta) and nobody
   gains by deviating; when everyone accepts everything, the healthy gain by deviating.
B. Does a learner find the optimal rule in a FIXED world? A small extra type (5% of the
   patients, same delta and nu as the unhealthy) learns, the others keep equilibrium-1
   rules, so the learner cannot move the world. Its rule is compared with Bellman's on the
   probe grid, and its patients' welfare under each rule is simulated on the same worlds.
C. The full game: every type learns at once, from "accept everything" and from "very
   selective". Welfare, discards, deviation gains and agreement with Bellman at the end.
Prints a report and saves it to results/bellman_qlearning.txt.
"""
import argparse
import sys
import time
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config, PatientType
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.policies.fixed import accept_all, safe_only
from kidneysim.training import train
from kidneysim import diagnostics as dg, metrics

LINES = []


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def base(path, eps=None, eta=None, horizon=40.0, warmup=20.0):
    p = load_config(path)
    p.horizon, p.warmup = horizon, warmup
    if eps is not None:
        p.expiry_rounds = int(round(eps * p.lambda_p))
    if eta is not None:
        p.eta = eta / p.lambda_p                       # paper units -> per round
    return p


def agreement_row(p, pols, brs, batch, j):
    grid = dg.probe_grid(p)
    m = dg.offered(p, batch, grid, j)
    d = m & dg.decisive(brs[j], grid, j)
    return dg.agreement(pols[j], brs[j], grid, j, mask=m), dg.agreement(pols[j], brs[j], grid, j, mask=d), int(d.sum())


def part_a():
    say("A. Bellman benchmark, level 0, fixed rules (500 patients/year, 3 worlds)")
    for label, cfg, policy in [("equilibrium-1 rules", "configs/level0_eq1.yaml", None),
                               ("everyone accepts everything", "configs/level0.yaml", "accept_all")]:
        p = base(cfg)
        if policy:
            p.policy = policy
        mech, pols = make_mechanism(p), make_policies(p)
        rows, brs, batch = dg.deviation_test(p, mech, pols, seeds=(0, 1, 2))
        t_safe = np.mean([metrics.waits(i, r, p)[0] for i, r in batch])
        say(f"  {label}: T_safe = {t_safe:.3f}")
        for j, row in enumerate(rows):
            t = p.patient_types[j]
            theory = t_safe - np.log(1 / t.nu) / t.delta
            say(f"    {t.name:9} best response: accept a risky kidney while wait < {brs[j].threshold():.2f}"
                f" (theory {max(theory, 0):.2f})   gain by deviating: model {row['model_gain']:+.4f},"
                f" simulated {row['sim_gain']:+.4f}   welfare {row['welfare']:.3f}")


def part_b(level, cfg, eta):
    say(f"\nB. Fixed world, {level}: a 5% learner type, the others keep equilibrium-1 rules")
    say(f"   {'learner':<18}{'rounds':>7}{'time':>7}{'agree offered':>15}{'agree decisive':>16}"
        f"{'welfare: learner':>18}{'Bellman':>9}{'accept all':>12}{'safe only':>11}")
    seeds = tuple(range(10))
    for learner in ("qlearning", "learned"):
        p = base(cfg, eta=eta)
        p.patient_types = [PatientType("healthy", 0.475, 0.15, 0.4, policy="safe_only"),
                           PatientType("unhealthy", 0.475, 0.5, 0.6, policy="accept_all"),
                           PatientType("learner", 0.05, 0.5, 0.6, policy=learner)]
        mech, pols = make_mechanism(p), make_policies(p)
        if hasattr(pols[2], "explorers"):
            pols[2].explorers = 0.2            # a small type: exploring cannot move the world
        start = time.time()
        history = train(p, mech, pols, rounds=40, per_round=2)
        rows, brs, batch = dg.deviation_test(p, mech, pols, seeds=seeds)
        offered, decisive, n = agreement_row(p, pols, brs, batch, 2)
        fixed = {}
        for name, rule in [("accept all", accept_all(2, p)), ("safe only", safe_only(2, p))]:
            alt = list(pols)
            alt[2] = rule
            b = dg.simulate_batch(p, mech, alt, seeds, record_offers=False)
            fixed[name] = np.mean([metrics.welfare(i, r, p, 2) for i, r in b])
        say(f"   {learner:<18}{len(history):>7}{time.time() - start:>6.0f}s{offered:>15.3f}{decisive:>12.3f} (n={n})"
            f"{rows[2]['welfare']:>14.3f}{rows[2]['welfare_deviating']:>9.3f}{fixed['accept all']:>12.3f}{fixed['safe only']:>11.3f}")


def part_c(level, cfg, eps, eta):
    say(f"\nC. Full game, {level} (eps = {eps}" + (f", eta = {eta})" if eta else ")"))
    say(f"   {'learner (start)':<22}{'rounds':>7}{'time':>7}{'welfare h / u':>16}{'discard':>9}"
        f"{'gain h / u (model)':>21}{'agree decisive h / u':>23}")
    for name in ("learned", "learned_selective", "qlearning", "qlearning_selective",
                 "bellman", "bellman_selective"):
        p = base(cfg, eps=eps, eta=eta)
        p.policy = name
        mech, pols = make_mechanism(p), make_policies(p)
        start = time.time()
        history = train(p, mech, pols, rounds=30, per_round=2)
        rows, brs, batch = dg.deviation_test(p, mech, pols, seeds=(0, 1, 2), simulate_gain=False)
        agree = [agreement_row(p, pols, brs, batch, j)[1] for j in range(2)]
        discard = np.mean([metrics.discard_rate(i, r, p) for i, r in batch])
        say(f"   {name:<22}{len(history):>7}{time.time() - start:>6.0f}s"
            f"{rows[0]['welfare']:>9.3f} / {rows[1]['welfare']:.3f}{100 * discard:>8.1f}%"
            f"{rows[0]['model_gain']:>12.4f} / {rows[1]['model_gain']:.4f}"
            f"{agree[0]:>14.3f} / {agree[1]:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="parts A and B only")
    args = parser.parse_args()
    part_a()
    part_b("level 0", "configs/level0.yaml", None)
    part_b("level 1 (eta = 1)", "configs/level1.yaml", 1.0)
    if not args.quick:
        part_c("level 0", "configs/level0.yaml", 0.6, None)
        part_c("level 0, AJQ's knife edge", "configs/level0.yaml", 0.46, None)
        part_c("level 1", "configs/level1.yaml", 0.46, 1.0)
    with open("results/bellman_qlearning.txt", "w") as f:
        f.write("\n".join(LINES) + "\n")
    print("\nsaved to results/bellman_qlearning.txt")


if __name__ == "__main__":
    main()
