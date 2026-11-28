"""Run one simulation and save the three tables.

    python run.py configs/level0.yaml --seed 0
    python run.py configs/level0.yaml --seed 0 --offers   # also save every offer
"""
import argparse
import shutil
from pathlib import Path
import numpy as np

from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.output import make_tables, check_invariants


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

    summary(tables, params)
    print(f"\nsaved to {folder}/")


def summary(tables, params):
    """A few numbers to check a run at a glance (after the warm-up)."""
    pat, kid = tables["patients"], tables["kidneys"]
    pat = pat[pat.arrival > params.warmup]
    kid = kid[kid.arrival > params.warmup]
    print("patients:", pat.outcome.value_counts().to_dict())
    print("kidneys: ", kid.groupby("organ_type").outcome.value_counts().unstack(fill_value=0).to_dict("index"))
    used = kid[kid.outcome == "transplanted"]
    arrival = tables["patients"].set_index("patient_id").arrival
    wait = used.arrival.values - arrival.loc[used.recipient_id].values
    for organ in ["safe", "risky"]:
        w = wait[used.organ_type.values == organ]
        if len(w):
            print(f"mean wait before a {organ} kidney: {w.mean():.2f} years")


if __name__ == "__main__":
    main()
