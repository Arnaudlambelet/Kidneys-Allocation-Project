"""Level 0: do learning patients find AJQ's equilibria on their own?

    python experiments/learn_level0.py                 # 500 patients/year (fast)
    python experiments/learn_level0.py --scale 2000    # closer to the theory, slower

Both patient types learn (LearnedThreshold), starting either from
"accept every risky kidney" or from "refuse every risky kidney".
Each round prints what patients currently do and what it produces.
"""
import argparse
import sys
import numpy as np
sys.path.insert(0, ".")
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate, KIDNEY_TRANSPLANTED, EXPIRED
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train


def summary(p, batch):
    """Mean wait before a safe / risky kidney, share of risky kidneys that expired,
    and share of all kidneys not transplanted (expired or exhausted)."""
    safe, risky, disc, disc_all = [], [], [], []
    for inst, raw in batch:
        k = raw["kidneys"]
        late = inst.k_arrival > p.warmup
        used = late & (k["outcome"] == KIDNEY_TRANSPLANTED)
        w = inst.k_arrival[used] - inst.p_arrival[k["recipient"][used]]
        r = inst.k_risky[used]
        safe.append(w[~r].mean())
        risky.append(w[r].mean() if r.any() else np.nan)
        disc.append((k["outcome"][late & inst.k_risky] == EXPIRED).mean())
        disc_all.append((k["outcome"][late] != KIDNEY_TRANSPLANTED).mean())
    return np.mean(safe), np.nanmean(risky) if not np.isnan(risky).all() else np.nan, np.mean(disc), np.mean(disc_all)


def show_threshold(x):
    return "always" if np.isinf(x) else ("never" if x == 0 else f"if wait < {x:.2f}")


parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=int, default=500, help="patients per year")
SCALE = parser.parse_args().scale


def run(start):
    p = load_config("configs/level0.yaml")
    p.horizon, p.warmup = 40, 20
    p.lambda_p, p.lambda_s, p.lambda_r = SCALE, 0.4 * SCALE, 0.4 * SCALE
    p.expiry_rounds = round(0.46 * SCALE)
    p.policy = "learned" if start == "accept" else "learned_selective"
    mech, policies = make_mechanism(p), make_policies(p)
    print(f"\n=== start: {start} every risky kidney ({SCALE} patients/year) ===")
    print(f"{'round':>5}  {'healthy accepts risky':<24}{'unhealthy accepts risky':<26}"
          f"{'T_safe':>7}{'T_risky':>9}{'discarded':>11}{'lost (all)':>12}")

    def on_round(r, batch, pols):
        ts, tr, d, d_all = summary(p, batch)
        print(f"{r + 1:>5}  {show_threshold(pols[0].threshold()):<24}"
              f"{show_threshold(pols[1].threshold()):<26}{ts:>7.2f}{tr:>9.2f}"
              f"{100 * d:>10.1f}%{100 * d_all:>11.1f}%")

    train(p, mech, policies, rounds=30, per_round=2, on_round=on_round)

    # evaluate the learned policies, frozen, on new worlds
    batch = []
    for s in range(3):
        inst = make_instance(p, s)
        batch.append((inst, simulate(p, inst, mech, policies, np.random.default_rng(s),
                                     record_offers=False)))
    ts, tr, d, d_all = summary(p, batch)
    print(f"final (frozen, 3 new worlds): T_safe {ts:.2f}, T_risky {tr:.2f}, "
          f"discarded {100 * d:.1f}%, lost (all kidneys) {100 * d_all:.1f}%")
    print("AJQ eq.1: healthy never, unhealthy accept;  T_safe 1.49, T_risky 0.45, discarded 0%")
    print("AJQ eq.2: nobody accepts;                    T_safe 3.31, all risky discarded")


if __name__ == "__main__":
    run("accept")
    run("refuse")
