"""The three output tables (patients, kidneys, offers) and their invariants; saving the output
of experiments (recorded_output, save_result)."""
import io
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from .compatibility import BLOOD_GROUPS
from .engine import WAITING, TRANSPLANTED, EXITED, KIDNEY_TRANSPLANTED, EXPIRED, EXHAUSTED

PATIENT_OUTCOME = {WAITING: "censored", TRANSPLANTED: "transplanted", EXITED: "exited"}
KIDNEY_OUTCOME = {KIDNEY_TRANSPLANTED: "transplanted", EXPIRED: "expired", EXHAUSTED: "exhausted"}


def make_tables(raw, inst, params):
    """Turn the raw arrays returned by simulate() into three DataFrames."""
    names = np.array([t.name for t in params.patient_types])
    health = np.array([t.health or t.name for t in params.patient_types])   # sub-types: their health type
    p, k, o = raw["patients"], raw["kidneys"], raw["offers"]
    groups = np.array(BLOOD_GROUPS)

    patients = pd.DataFrame({
        "patient_id": np.arange(len(inst.p_arrival)),
        "patient_type": names[inst.p_type],
        "health_type": health[inst.p_type],
        "blood_group": groups[inst.p_blood],
        "cpra": inst.p_cpra,
        "nu": inst.p_nu,
        "arrival": inst.p_arrival,
        "end": p["end"],
        "outcome": pd.Series(p["status"]).map(PATIENT_OUTCOME),
        "kidney_id": p["kidney"],
        "utility": p["utility"],
    })
    kidneys = pd.DataFrame({
        "kidney_id": np.arange(len(inst.k_arrival)),
        "organ_type": np.where(inst.k_risky, "risky", "safe"),
        "blood_group": groups[inst.k_blood],
        "arrival": inst.k_arrival,
        "outcome": pd.Series(k["outcome"]).map(KIDNEY_OUTCOME),
        "rounds": k["rounds"],
        "n_offers": k["n_offers"],
        "cit_hours": k["cit"],
        "kappa": k["kappa"],
        "recipient_id": k["recipient"],
    })
    offers = pd.DataFrame({
        "kidney_id": o["kidney"], "patient_id": o["patient"], "time": o["time"],
        "patient_type": names[o["patient_type"]], "nu": o["nu"],
        "organ_type": np.where(o["risky"], "risky", "safe"),
        "d": o["d"], "wait": o["wait"], "position": o["position"],
        "accepted": o["accepted"],
    }) if o else pd.DataFrame()
    return {"patients": patients, "kidneys": kidneys, "offers": offers}


def check_invariants(tables, inst, params):
    """Raise AssertionError if a run breaks one of the basic rules."""
    pat, kid = tables["patients"], tables["kidneys"]
    used = kid[kid.outcome == "transplanted"]

    # every patient and every kidney ends exactly once
    assert pat.outcome.notna().all() and kid.outcome.notna().all()
    # nobody receives two kidneys, and records agree on both sides
    assert used.recipient_id.is_unique
    assert (pat.loc[used.recipient_id, "kidney_id"].values == used.kidney_id.values).all()
    assert (pat.outcome == "transplanted").sum() == len(used)
    # a kidney never goes beyond epsilon rounds
    assert (kid.rounds <= params.expiry_rounds).all()
    # the recipient was on the list when the kidney arrived
    rec = pat.loc[used.recipient_id]
    assert (rec.arrival.values <= used.arrival.values).all()
    assert (rec.end.values == used.arrival.values).all()
    assert (inst.p_deadline[used.recipient_id] >= used.arrival.values).all()


# ---------------------------------------------------------------- saving experiment results

class recorded_output:
    """Context manager: everything printed inside still goes to the screen and is also kept,
    so an experiment can save exactly what it printed (save_result)."""

    def __enter__(self):
        self.screen, self.kept = sys.stdout, io.StringIO()
        sys.stdout = self
        return self

    def write(self, text):
        self.screen.write(text)
        self.kept.write(text)

    def flush(self):
        self.screen.flush()

    def __exit__(self, *exc):
        sys.stdout = self.screen

    def text(self):
        return self.kept.getvalue()


def git(*args):
    """What a git command prints; '' without Git (not installed, or not a repository)."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def save_result(name, text, script=None, table=None):
    """Write an experiment's output to results/<script>/<name>.txt (script = the running file).
    A previous file of that name is first moved to
    results/archive/<script>_<name>_<its date>_<its commit>.txt. Each file starts with the exact
    command, the date, the git commit and whether the working tree had uncommitted changes.
    table (a DataFrame): also saved as <name>.csv next to it (archived the same way)."""
    script = script or Path(sys.argv[0]).stem
    path = Path("results") / script / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        header = dict(line.split(": ", 1) for line in path.read_text(encoding="utf-8").splitlines()[:4] if ": " in line)
        stamp = header.get("date", "unknown").replace(":", "-").replace(" ", "_")
        archive = Path("results") / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        # names may contain dots; a script with a folder (out/years) gives one flat archive name
        old = f"{script}_{name}_{stamp}_{header.get('commit', 'unknown')}".replace("/", "_")
        path.replace(archive / (old + ".txt"))
        csv = path.parent / f"{name}.csv"
        if csv.exists():
            csv.replace(archive / (old + ".csv"))
    header = (f"command: python {' '.join(sys.argv)}\n"
              f"date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
              f"commit: {git('rev-parse', '--short', 'HEAD') or 'unknown'}\n"
              f"uncommitted changes: {'yes' if git('status', '--porcelain') else 'no'}\n\n")
    path.write_text(header + text, encoding="utf-8")
    if table is not None:
        table.to_csv(path.parent / f"{name}.csv", index=False)
    print(f"saved {path}" + (" and its .csv" if table is not None else ""))
    return path
