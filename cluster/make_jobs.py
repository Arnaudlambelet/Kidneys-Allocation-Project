"""Job lists of every cell behind the report, one file per block in cluster/jobs/<block>.txt (one cell per line).
    python cluster/make_jobs.py"""
from pathlib import Path
import pandas as pd

JOBS = Path(__file__).parent / "jobs"
LAMBDA_P = 500
AGENTS = ["tabular_q", "value_network", "bandit", "best_response_q"]
MECHANISMS = ["--mechanism fcfs", "--mechanism batch --batch-size 10", "--mechanism oracle", "--mechanism predictor",
              "--mechanism pi", "--mechanism random_order", "--mechanism lottery --lottery-m 10"]
SEEDS = [1000 * (2 * k - 1) for k in range(1, 11)]       # training seeds 1000, 3000, ..., 19000
NAIVE_M, NAIVE_K = [0, 10, 25, 50], [1, 10, 30]          # designs of the naive-vs-adaptive planner


def seed_flag(seed):
    return "" if seed == 1000 else f" --train-seed {seed}"


def lottery(m, c):
    """Lottery m at context c, or None when m reaches the offer budget (then it is FCFS)."""
    return None if m >= int(round(c.eps * LAMBDA_P)) else f"--mechanism lottery --lottery-m {int(m)}"


def planner_cell(c, agent, mech, extra=""):
    context = (f"--eps {c.eps:g} --eta-paper 1 --sr {c.sr:g} --risky-share {c.risky:g} "
               f"--unhealthy-share {c.unhealthy:g} --out planner")
    return f"{context} {mech} --agent {agent} {extra}".strip()


blocks = {}
# B. level 0 (AJQ Example 1: eta = 0, eps = 0.46, FCFS), every agent from both starts
blocks["B_level0"] = [f"--eps 0.46 --eta-paper 0 --mechanism fcfs --start {start} --agent {a} --out report_B{seed_flag(s)}"
                      for s in SEEDS for start in ("accept", "refuse") for a in AGENTS]
# C. convergence: 100 rounds without early stopping, outcomes of the training worlds logged per round
blocks["C_convergence"] = [
    f"--eps 0.1 --eta-paper 1 {m} --agent {a} --rounds 100 --no-early-stop --no-checks --out report_C{seed_flag(s)}"
    for s in SEEDS[:2] for a in AGENTS
    for m in ["--mechanism fcfs", "--mechanism pi", "--mechanism lottery --lottery-m 10"]]
# A. base case: every agent under every mechanism, both eps, both starts, 10 training seeds
blocks["A_core"] = [f"--eps {eps:g} --eta-paper 1 {m} --start {start} --agent {a} --out report_A{seed_flag(s)}"
                    for s in SEEDS for eps in (0.1, 0.46) for start in ("accept", "refuse")
                    for a in AGENTS for m in MECHANISMS]
# quick check for a laptop: the base case of the report (eps 0.1, start accept) with one training seed
blocks["quick_base_case"] = [line for line in blocks["A_core"]
                             if line.startswith("--eps 0.1 ") and "--start accept" in line and "--train-seed" not in line]
# D. market maps: risky share x unhealthy share, eps 0.1, 3 training seeds
blocks["D_market"] = [
    f"--eps 0.1 --eta-paper 1 {m} --risky-share {r:g} --unhealthy-share {u:g} --agent {a} --out report_D{seed_flag(s)}"
    for s in SEEDS[:3] for r in (0.1, 0.3, 0.5, 0.7, 0.9) for u in (0.1, 0.3, 0.5, 0.7, 0.9)
    for a in AGENTS for m in MECHANISMS]
# F. robustness: decision noise, yearly supply shocks, blood groups and crossmatch
blocks["F_robustness"] = [
    f"--eps 0.1 --eta-paper 1 {m} --agent {a} {variant} --out report_F{seed_flag(s)}"
    for s in SEEDS[:5]
    for variant in ("--decision-noise 0.1", "--kidney-rate-sd 0.2",
                    "--abo-rule identical --crossmatch --permissible --patient-blood donor")
    for a in AGENTS for m in MECHANISMS]
# G. expiry x deterioration grid, base market, 3 training seeds
blocks["G_eps_eta"] = [f"--eps {eps:g} --eta-paper {eta:g} {m} --agent {a} --out report_G{seed_flag(s)}"
                       for s in SEEDS[:3] for eps in (0.02, 0.05, 0.1, 0.2, 0.46) for eta in (0, 0.5, 1, 2, 4)
                       for a in AGENTS for m in MECHANISMS]
# H. frozen predictor: best-response Q under the predictor trained with tabular Q's (uncongested) patients in
# block A, frozen (it no longer learns); compared with block A's predictor that learns. Run after block A.
blocks["H_frozen_predictor"] = [
    f"--eps {eps:g} --eta-paper 1 --mechanism predictor --agent best_response_q "
    f"--mechanism-from eps{eps:g}_eta1_predictor_tabular_q --out report_A{seed_flag(s)}"
    for s in SEEDS for eps in (0.1, 0.46)]

# E. planner, 120 context points: (1) adaptive: every agent re-learns under the 7 mechanisms (lottery m and
# batch k of the point) and under the naive designs; (2) naive: rules learned at lottery 10 / batch 10 (and,
# for best-response Q on the first 40 points, at FCFS) frozen and evaluated under the other designs;
# (3) replications of the first 10 points (best-response Q, seeds 3000 and 5000, start refuse)
points = pd.read_csv(JOBS / "planner_contexts.csv")
train, frozen = [], []
for a in AGENTS:
    for c in points.itertuples():
        designs = ["--mechanism fcfs", f"--mechanism batch --batch-size {c.k}", "--mechanism oracle",
                   "--mechanism predictor", "--mechanism pi", "--mechanism random_order",
                   lottery(c.m, c) or "--mechanism fcfs"]
        naive = ([lottery(m, c) for m in NAIVE_M if lottery(m, c)]
                 + [f"--mechanism batch --batch-size {k}" for k in NAIVE_K])
        train += [planner_cell(c, a, d) for d in designs + naive]
        if lottery(10, c):
            frozen += [planner_cell(c, a, lottery(m, c), "--no-checks --frozen-from lottery_10")
                       for m in NAIVE_M if m != 10 and lottery(m, c)]
        frozen += [planner_cell(c, a, f"--mechanism batch --batch-size {k}", "--no-checks --frozen-from batch10")
                   for k in NAIVE_K if k != 10]
        if a == "best_response_q" and c.point < 40:
            frozen += [planner_cell(c, a, d, "--no-checks --frozen-from fcfs")
                       for d in designs[1:6] + naive if d != "--mechanism batch --batch-size 1"]
replications = [planner_cell(c, "best_response_q", d, extra)
                for c in points.itertuples() if c.point < 10
                for d in ["--mechanism fcfs", f"--mechanism batch --batch-size {c.k}", "--mechanism oracle",
                          "--mechanism predictor", "--mechanism pi", "--mechanism random_order",
                          lottery(c.m, c) or "--mechanism fcfs"]
                for extra in ("--train-seed 3000", "--train-seed 5000", "--start refuse")]
blocks["E_planner_train"] = list(dict.fromkeys(train + replications))
blocks["E_planner_frozen"] = list(dict.fromkeys(frozen))      # after E_planner_train (needs its saved rules)
# I. yearly variability on the same 120 markets: kidney supply (sd 0.2) and patient mix (sd 0.3) drawn again each
# year; the 7 mechanisms, every agent, training seed 1000; paired with the stable cells of block E
blocks["I_variability"] = list(dict.fromkeys(
    planner_cell(c, a, d).replace("--out planner", "--out planner_var --kidney-rate-sd 0.2 --patient-share-sd 0.3")
    for a in AGENTS for c in points.itertuples()
    for d in ["--mechanism fcfs", f"--mechanism batch --batch-size {c.k}", "--mechanism oracle", "--mechanism predictor",
              "--mechanism pi", "--mechanism random_order", lottery(c.m, c) or "--mechanism fcfs"]))

JOBS.mkdir(exist_ok=True)
for name, lines in blocks.items():
    (JOBS / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{name}: {len(lines)} cells")
