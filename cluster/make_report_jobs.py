"""Job lists of the report run (tag report-v1), one file per block in cluster/jobs/report_<block>.txt.
Order of the run: C, B, A, D, F, E (see RUN_CLUSTER.md)."""
from pathlib import Path

JOBS = Path(__file__).parent / "jobs"
AGENTS = {"threshold": "--agent threshold",
          "bandit": "--agent bandit",
          "value_network": "--agent value_network",
          "qlambda": "--agent qlearning",                                   # our Q(lambda = 1), greedy-path targets
          "best_response": "--agent qlearning --qlearning-target best_response"}   # Arnaud's class
MECHANISMS = ["--mechanism fcfs", "--mechanism batch10", "--mechanism oracle", "--mechanism predictor",
              "--mechanism pi", "--mechanism fcfs_random_0", "--mechanism fcfs_first --fcfs-first 10"]
SEEDS = [1000 * (2 * k - 1) for k in range(1, 11)]       # 1000, 3000, ..., 19000 (as in results/final)


def seed_flag(seed):
    return "" if seed == 1000 else f" --train-seed {seed}"


blocks = {}
# C. convergence: 100 rounds without early stopping, outcomes of the training worlds logged per round
blocks["C_convergence"] = [
    f"--eps 0.1 --eta-paper 1 {m} {a} --rounds 100 --no-early-stop --no-checks --out report_C{seed_flag(s)}"
    for s in SEEDS[:2] for a in AGENTS.values()
    for m in ["--mechanism fcfs", "--mechanism pi", "--mechanism fcfs_first --fcfs-first 10"]]
# B. level 0 (AJQ Example 1: eta = 0, eps = 0.46, FCFS), every agent from both starts, with the checks
blocks["B_level0"] = [
    f"--eps 0.46 --eta-paper 0 --mechanism fcfs --start {start} {a} --out report_B{seed_flag(s)}"
    for s in SEEDS for start in ("accept", "refuse") for a in AGENTS.values()]
# A. core grid: every agent under every mechanism, both eps, both starts, 10 training seeds
blocks["A_core"] = [
    f"--eps {eps:g} --eta-paper 1 {m} --start {start} {a} --out report_A{seed_flag(s)}"
    for s in SEEDS for eps in (0.1, 0.46) for start in ("accept", "refuse")
    for a in AGENTS.values() for m in MECHANISMS]
# D. market maps: risky share x unhealthy share, eps 0.1, 3 training seeds
blocks["D_market"] = [
    f"--eps 0.1 --eta-paper 1 {m} --risky-share {r:g} --unhealthy-share {u:g} {a} --out report_D{seed_flag(s)}"
    for s in SEEDS[:3] for r in (0.1, 0.3, 0.5, 0.7, 0.9) for u in (0.1, 0.3, 0.5, 0.7, 0.9)
    for a in AGENTS.values() for m in MECHANISMS]
# F. robustness: decision noise; a yearly supply factor (log-normal, independent per kidney type); blood-group
# and crossmatch compatibility (identical groups, permissible for the highly sensitized, patients' groups with
# the donor shares)
blocks["F_robustness"] = [
    f"--eps 0.1 --eta-paper 1 {m} {a} {variant} --out report_F{seed_flag(s)}"
    for s in SEEDS[:5]
    for variant in ("--decision-noise 0.1", "--kidney-rate-sd 0.2",
                    "--abo-rule identical --crossmatch --permissible --patient-blood donor")
    for a in AGENTS.values() for m in MECHANISMS]
# E. planner completed: value network and Q(lambda) on points 0-39 (same cells as the threshold block),
# threshold and bandit on points 40-119 (same cells as the best-response blocks 2 and 3)
threshold_0_39 = (JOBS / "planner_6_threshold.txt").read_text().splitlines()
br_40_119 = [line for b in ("planner_2_best_response", "planner_3_best_response")
             for line in (JOBS / f"{b}.txt").read_text().splitlines()]
blocks["E_planner"] = (
    [line.replace(AGENTS["threshold"], AGENTS[a]) for a in ("value_network", "qlambda") for line in threshold_0_39]
    + [line.replace(AGENTS["best_response"], AGENTS[a]) for a in ("threshold", "bandit") for line in br_40_119])

for name, lines in blocks.items():
    (JOBS / f"report_{name}.txt").write_text("\n".join(lines) + "\n")
    print(f"report_{name}: {len(lines)} cells")
