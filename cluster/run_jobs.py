"""Run the cells of a job list on this machine, several at a time (Windows, macOS or Linux):
    python cluster/run_jobs.py cluster/jobs/quick_base_case.txt --jobs 4"""
import argparse
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def run_cell(arguments):
    """One call of experiments/scenarios.py; its exit status and seconds go to results/cluster_progress.txt
    and its errors to results/cluster_errors.txt (the same lines as cluster/run_one.sh)."""
    start = time.time()
    with open(RESULTS / "cluster_errors.txt", "a", encoding="utf-8") as errors:
        status = subprocess.run([sys.executable, "-u", "experiments/scenarios.py", *shlex.split(arguments)],
                                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=errors).returncode
    with open(RESULTS / "cluster_progress.txt", "a", encoding="utf-8") as progress:
        progress.write(f"{datetime.now():%m-%d %H:%M:%S} exit {status} {time.time() - start:.0f}s {arguments}\n")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job_list", help="one line of scenarios.py arguments per cell, e.g. cluster/jobs/A_core.txt")
    parser.add_argument("--jobs", type=int, default=1, help="cells run at the same time (one core each)")
    args = parser.parse_args()
    cells = [line.strip() for line in Path(args.job_list).read_text(encoding="utf-8").splitlines() if line.strip()]
    RESULTS.mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:       # threads only wait for their cell's own process
        statuses = list(pool.map(run_cell, cells))
    failed = sum(status != 0 for status in statuses)
    print(f"{len(cells)} cells, {failed} failed" + (" (see results/cluster_errors.txt)" if failed else ""))
