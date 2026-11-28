"""The three output tables (patients, kidneys, offers) and their invariants."""
import numpy as np
import pandas as pd
from .engine import WAITING, TRANSPLANTED, EXITED, KIDNEY_TRANSPLANTED, EXPIRED, EXHAUSTED

PATIENT_OUTCOME = {WAITING: "censored", TRANSPLANTED: "transplanted", EXITED: "exited"}
KIDNEY_OUTCOME = {KIDNEY_TRANSPLANTED: "transplanted", EXPIRED: "expired", EXHAUSTED: "exhausted"}


def make_tables(raw, inst, params):
    """Turn the raw arrays returned by simulate() into three DataFrames."""
    names = np.array([t.name for t in params.patient_types])
    p, k, o = raw["patients"], raw["kidneys"], raw["offers"]

    patients = pd.DataFrame({
        "patient_id": np.arange(len(inst.p_arrival)),
        "patient_type": names[inst.p_type],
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
