"""Step 1 of the surrogate: run the simulator on many settings and save one row each.

    python experiments/run_sweep.py                                   # level 0 (default)
    python experiments/run_sweep.py --config configs/sweep_level1.yaml --jobs 4
    python experiments/run_sweep.py --n 20 --jobs 4                   # quick try

Saves the CSV named by `output` in the YAML. If the file exists, configurations already
done are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
sys.path.insert(0, ".")
from kidneysim.sweep import latin_hypercube, run_config

def load_sweep(path):
    with open(path) as f:
        return yaml.safe_load(f)


def one(args):
    """Run configuration number i (top-level function, so processes can pickle it)."""
    sweep, i, x = args
    start = time.time()
    row = {"config_id": i}
    row.update(run_config(sweep, x))
    row["seconds"] = round(time.time() - start, 1)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="number of configurations (default: YAML)")
    parser.add_argument("--jobs", type=int, default=1, help="processes in parallel")
    parser.add_argument("--config", default="configs/sweep_level0.yaml")
    args = parser.parse_args()

    sweep = load_sweep(args.config)
    OUT = Path(sweep["output"])
    n = args.n or sweep["n_configs"]
    bounds = {k: tuple(v) for k, v in sweep["inputs"].items()}
    configs = latin_hypercube(n, bounds, np.random.default_rng(sweep["sampling_seed"]))

    done = set(pd.read_csv(OUT).config_id) if OUT.exists() else set()
    todo = [(sweep, i, x) for i, x in enumerate(configs) if i not in done]
    print(f"{n} configurations, {len(done)} already done, {len(todo)} to run ({args.jobs} jobs)")

    OUT.parent.mkdir(exist_ok=True)
    with Pool(args.jobs) as pool:
        for k, row in enumerate(pool.imap_unordered(one, todo)):
            # append each row as soon as it is ready (safe to interrupt)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            inputs = "  ".join(f"{name} {row[name]:.2f}" for name in bounds)
            print(f"[{k + 1:>3}/{len(todo)}] {inputs}  ->  welfare {row['welfare_all']:.3f}  "
                  f"discard {100 * row['discard']:5.1f}%  ({row['seconds']} s)")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
