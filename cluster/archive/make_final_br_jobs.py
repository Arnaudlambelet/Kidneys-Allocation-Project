"""Jobs: the best-response column of results/final rerun with Arnaud's Q-learning class (5 seeds), and the
frozen-predictor test (predictor trained against threshold learners, frozen, then best-response patients learn)."""
MECHANISMS = ["--mechanism fcfs", "--mechanism batch10", "--mechanism oracle", "--mechanism predictor",
              "--mechanism pi", "--mechanism fcfs_random_0", "--mechanism fcfs_first --fcfs-first 10"]
SEEDS = [1000, 3000, 5000, 7000, 9000]
BR = "--agent qlearning --qlearning-target best_response"
rerun = [f"--eps {eps:g} --eta-paper 1 {m} --start {start} {BR} --train-seed {seed} --out final_br"
         for seed in SEEDS for eps in (0.1, 0.46) for start in ("accept", "refuse") for m in MECHANISMS]
source = [f"--eps 0.1 --eta-paper 1 --mechanism predictor --start accept --agent threshold --train-seed {seed} "
          f"--out final_br --no-checks" for seed in SEEDS]
frozen = [f"--eps 0.1 --eta-paper 1 --mechanism predictor --start {start} {BR} --train-seed {seed} --out final_br "
          f"--mechanism-from eps0.1_eta1_predictor" + ("" if seed == 1000 else f"_train{seed}")
          for seed in SEEDS for start in ("accept", "refuse")]
for name, lines in [("rerun", rerun), ("predictor_source", source), ("predictor_frozen", frozen)]:
    open(f"cluster/jobs/final_br_{name}.txt", "w").write("\n".join(lines) + "\n")
    print(name, len(lines))
