"""Job lists of the naive-planner evaluation on all 120 context points and the 5 agents (code of report-v1
unchanged; the cells have the same arguments, hence names, as experiments/planner.py's waves 0a-0c).
  naive_train:  each agent trains under the lottery m in {0, 10, 25, 50} and the batch k in {1, 10, 30}
                (the adaptive planner: patients re-learn at every design; m = 10 and k = 10 are also the
                sources of the frozen rules) and under FCFS (gains);
  naive_frozen: the rules learned at m = 10 (k = 10) frozen and evaluated at the other m (k): the naive planner.
Writes results/naive_train.txt and results/naive_frozen.txt (results/ is ignored by git, so the checkout
stays clean); the frozen list must run after the training list.
    python cluster/make_naive_jobs.py"""
from pathlib import Path
import pandas as pd

LAMBDA_P = 500
AGENTS = {"threshold": "--agent threshold", "bandit": "--agent bandit", "value_network": "--agent value_network",
          "qlambda": "--agent qlearning", "best_response": "--agent qlearning --qlearning-target best_response"}
NAIVE_M, NAIVE_K = [0, 10, 25, 50], [1, 10, 30]


def lottery_m(m, c):
    """As planner.lottery_m: m is at most the offer budget (m = budget is FCFS); None when it reaches it."""
    return None if m >= int(round(c.eps * LAMBDA_P)) else int(m)


def job(c, agent, mech, extra=""):
    context = (f"--eps {c.eps:g} --eta-paper 1 --sr {c.sr:g} --risky-share {c.risky:g} "
               f"--unhealthy-share {c.unhealthy:g} --out planner")
    return f"{context} {mech} {AGENTS[agent]} {extra}".strip()


points = pd.read_csv(Path(__file__).parent / "jobs" / "planner_contexts.csv")
train, frozen = [], []
for agent in AGENTS:
    for c in points.itertuples():
        m10 = lottery_m(10, c)
        lotteries = [lottery_m(m, c) for m in NAIVE_M if lottery_m(m, c) is not None]
        train.append(job(c, agent, "--mechanism fcfs"))
        train += [job(c, agent, f"--mechanism fcfs_first --fcfs-first {m}") for m in lotteries]
        train += [job(c, agent, f"--mechanism batch --batch-size {k}") for k in NAIVE_K]
        if m10 is not None:
            frozen += [job(c, agent, f"--mechanism fcfs_first --fcfs-first {m}", f"--no-checks --frozen-from fcfs_first_{m10}")
                       for m in lotteries if m != m10]
        frozen += [job(c, agent, f"--mechanism batch --batch-size {k}", "--no-checks --frozen-from batch10")
                   for k in NAIVE_K if k != 10]
for name, lines in [("naive_train", train), ("naive_frozen", frozen)]:
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.txt").write_text("\n".join(lines) + "\n")
    print(f"results/{name}.txt: {len(lines)} cells")
