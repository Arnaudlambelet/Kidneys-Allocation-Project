"""Run one simulation and save the three tables.

    python run.py configs/level0.yaml --seed 0
    python run.py configs/level0.yaml --seed 0 --offers   # also save every offer

Saves patients.csv, kidneys.csv (offers.csv), summary.csv (every measure of
kidneysim/metrics.py), config.yaml and git_commit.txt (the code version that made them).
"""
import argparse
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.output import make_tables, check_invariants
from kidneysim.metrics import summarize, ORGANS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offers", action="store_true", help="also save offers.csv (can be large)")
    args = parser.parse_args()

    params = load_config(args.config)
    inst = make_instance(params, args.seed)
    raw = simulate(params, inst, make_mechanism(params), make_policies(params),
                   np.random.default_rng(args.seed))
    tables = make_tables(raw, inst, params)
    check_invariants(tables, inst, params)

    name = Path(args.config).stem if args.config else "base"
    folder = Path("results") / f"{name}_{params.mechanism}_seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        if key != "offers" or args.offers:
            table.to_csv(folder / f"{key}.csv", index=False)
    shutil.copy(args.config or "configs/base.yaml", folder / "config.yaml")
    (folder / "git_commit.txt").write_text(git_commit() + "\n")
    m = summarize(tables, params)
    pd.Series(m, name="value").to_csv(folder / "summary.csv", index_label="measure")

    show_summary(m, params)
    print(f"\nsaved to {folder}/")


def git_commit():
    """Hash of the current commit, with '-dirty' if files were changed since (or 'unknown')."""
    try:
        git = lambda *args: subprocess.run(["git", *args], capture_output=True, text=True,
                                           check=True).stdout.strip()
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def show_summary(m, params):
    """A few numbers to check a run at a glance (after the warm-up, see kidneysim/metrics.py)."""
    for t in [t.name for t in params.patient_types]:
        print(f"{t:<10} patients {m[f'n_patients_{t}']}: transplanted {m[f'n_transplanted_{t}']}, "
              f"exited {m[f'n_exited_{t}']}, censored {m[f'n_censored_{t}']}  |  "
              f"share transplanted {m[f'share_transplanted_{t}']:.3f}, welfare {m[f'welfare_{t}']:.3f}")
    print(f"kidneys discarded: {m['n_discarded']} (expired {m['n_expired']}, exhausted {m['n_exhausted']}),"
          f" i.e. {100 * m['discard_risky']:.1f}% of risky, {100 * m['discard_all']:.1f}% of all")
    for o in ORGANS:
        print(f"mean wait before a {o} kidney: {m[f'wait_{o}']:.2f} years")


if __name__ == "__main__":
    main()
