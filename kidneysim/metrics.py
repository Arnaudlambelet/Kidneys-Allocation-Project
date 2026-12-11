"""Every result measure, in one place.

summarize(tables, params)        one run -> flat dict {measure name: number}
aggregate(summaries)             several seeds -> mean and 95% CI of each measure
compare(summaries_a, summaries_b) paired difference B - A on the same seeds, with 95% CI

Conventions:
- Only what happens after the warm-up is measured, because the list starts empty.
- Waiting times are measured per transplanted kidney arriving after the warm-up
  (kidney arrival - recipient arrival), not per patient: a per-patient average is
  biased by censoring, because late arrivals cannot have long waits.
- Discarded = not transplanted, i.e. expired (epsilon rounds of declines) or exhausted
  (no eligible patient left). Both counts are also given separately.
- Share transplanted and welfare (mean utility) only count patients whose fate is
  settled: arrived after the warm-up and at least `settle` years before the horizon
  (default 10). A settled patient still waiting at the horizon (rare by construction)
  counts as not transplanted, with utility 0; n_censored_settled_<type> shows how many.
- Rounds until acceptance and CIT are over transplanted kidneys.
- A mean over an empty set is NaN (no warning), e.g. the wait for a risky kidney when
  nobody accepts one.

Measure names (<o> = safe / risky, <t> = patient type name):
  wait_<o>, wait_<t>_<o>                         years
  n_discarded, n_expired, n_exhausted            counts
  discard_<o>, discard_all                       shares of kidneys
  risky_to_<t>                                   share of risky kidneys transplanted to type t
  rounds_<o>_{mean,median,q10,q90}, cit_<o>_{...}  over transplanted kidneys
  rounds_<t>_<o>, kappa_<o>, cit_all               means over transplanted kidneys
                                                 (declines before acceptance, quality, CIT)
  cit_transplanted_{mean,median,q10,q90}         CIT of every transplanted kidney (both organs)
  recipient_rank_{mean,median}                   seniority: patients who arrived before the recipient and
                                                 were still waiting when the kidney arrived (0 = the
                                                 longest-waiting patient got it), any mechanism
  share_lottery                                  fcfs_then_random: share of transplanted kidneys taken in
                                                 the random part (round >= q); NaN for other mechanisms
  n_patients_<t>, n_transplanted_<t>, n_exited_<t>, n_censored_<t>   after the warm-up
  share_transplanted_<t>, welfare_<t>, n_settled_<t>, n_censored_settled_<t>
  welfare_all                                    settled patients of every type

by_year(tables, params, inst) gives the same kind of measures per calendar year (one row per year,
warm-up included), to follow a world through good and bad years of kidney supply.
"""
import numpy as np
import pandas as pd
from scipy import stats

ORGANS = ["safe", "risky"]
QUANTILES = {"median": 0.5, "q10": 0.1, "q90": 0.9}


def mean_or_nan(x):
    """Mean of x, or NaN if x is empty (np.mean would warn)."""
    x = np.asarray(x, float)
    return x.mean() if len(x) else np.nan


def add_distribution(out, prefix, x):
    """Mean, median and 10% / 90% quantiles of x, NaN if x is empty."""
    x = np.asarray(x, float)
    out[f"{prefix}_mean"] = mean_or_nan(x)
    for name, q in QUANTILES.items():
        out[f"{prefix}_{name}"] = np.quantile(x, q) if len(x) else np.nan


def recipient_rank(patients, kidney_time, recipient_arrival, chunk=256):
    """For each transplanted kidney: how many patients arrived before its recipient and were still
    waiting when it arrived (arrival < recipient's, end > kidney time). Read from the outcomes only,
    so it works for every mechanism. In chunks of kidneys: a (chunk x patients) comparison at a time."""
    arrival, end = patients.arrival.values, patients.end.values
    rank = np.zeros(len(kidney_time))
    for start in range(0, len(kidney_time), chunk):
        t = kidney_time[start:start + chunk, None]
        a = recipient_arrival[start:start + chunk, None]
        rank[start:start + chunk] = ((arrival < a) & (end > t)).sum(axis=1)
    return rank


def summarize(tables, params, settle=10.0):
    """All measures of one run, from the tables of output.make_tables()."""
    pat, kid = tables["patients"], tables["kidneys"]
    types = [t.name for t in params.patient_types]
    out = {}

    # kidneys arriving after the warm-up
    kid = kid[kid.arrival > params.warmup]
    used = kid[kid.outcome == "transplanted"]
    recipient = pat.set_index("patient_id").loc[used.recipient_id]
    wait = used.arrival.values - recipient.arrival.values
    organ, rec_type = used.organ_type.values, recipient.patient_type.values
    for o in ORGANS:
        out[f"wait_{o}"] = mean_or_nan(wait[organ == o])
        for t in types:
            out[f"wait_{t}_{o}"] = mean_or_nan(wait[(organ == o) & (rec_type == t)])

    lost = (kid.outcome != "transplanted").values
    out["n_discarded"] = int(lost.sum())
    out["n_expired"] = int((kid.outcome == "expired").sum())
    out["n_exhausted"] = int((kid.outcome == "exhausted").sum())
    for o in ORGANS:
        out[f"discard_{o}"] = mean_or_nan(lost[kid.organ_type.values == o])
    out["discard_all"] = mean_or_nan(lost)
    # what each type actually does with risky kidneys (outcome, whatever the policy is)
    n_risky = (kid.organ_type == "risky").sum()
    for t in types:
        n = ((organ == "risky") & (rec_type == t)).sum()
        out[f"risky_to_{t}"] = n / n_risky if n_risky else np.nan

    for o in ORGANS:
        add_distribution(out, f"rounds_{o}", used.rounds.values[organ == o])
        add_distribution(out, f"cit_{o}", used.cit_hours.values[organ == o])
        out[f"kappa_{o}"] = mean_or_nan(used.kappa.values[organ == o])
        for t in types:
            out[f"rounds_{t}_{o}"] = mean_or_nan(used.rounds.values[(organ == o) & (rec_type == t)])
    out["cit_all"] = mean_or_nan(used.cit_hours.values)
    rank = recipient_rank(pat, used.arrival.values, recipient.arrival.values)
    out["recipient_rank_mean"], out["recipient_rank_median"] = mean_or_nan(rank), (np.median(rank) if len(rank) else np.nan)
    if params.mechanism == "fcfs_then_random":
        q = int(round(params.fcfs_share * params.expiry_rounds))
        out["share_lottery"] = mean_or_nan(used.rounds.values >= q)
    else:
        out["share_lottery"] = np.nan
    add_distribution(out, "cit_transplanted", used.cit_hours.values)

    # patients arriving after the warm-up; shares and welfare on settled ones only
    late = pat[pat.arrival > params.warmup]
    settled = late[late.arrival < params.horizon - settle]
    for t in types:
        mine = late[late.patient_type == t]
        for outcome in ["transplanted", "exited", "censored"]:
            out[f"n_{outcome}_{t}"] = int((mine.outcome == outcome).sum())
        out[f"n_patients_{t}"] = len(mine)
        s = settled[settled.patient_type == t]
        out[f"n_settled_{t}"] = len(s)
        out[f"n_censored_settled_{t}"] = int((s.outcome == "censored").sum())
        out[f"share_transplanted_{t}"] = mean_or_nan(s.outcome == "transplanted")
        out[f"welfare_{t}"] = mean_or_nan(s.utility)
        # nu drawn per patient: welfare by third of the type's nu range (only then, so the
        # measures of a point-mass world are unchanged)
        spec = params.patient_types[types.index(t)]
        if spec.nu_spread > 0:
            edges = spec.nu - spec.nu_spread + 2 * spec.nu_spread * np.array([1 / 3, 2 / 3])
            third = np.searchsorted(edges, s.nu.values, side="right")     # 0, 1, 2
            for k, name in enumerate(["low", "mid", "high"]):
                out[f"welfare_{t}_nu_{name}"] = mean_or_nan(s.utility.values[third == k])
    out["welfare_all"] = mean_or_nan(settled.utility)
    return out


def by_year(tables, params, inst=None, settle=10.0):
    """One row per calendar year y (kidneys and patients arriving in [y, y + 1)): the supply factors
    (from inst, 1 if constant), kidneys arriving, the share discarded, the wait of safe kidneys
    transplanted, the list size at the start of the year, and the welfare of the patients arriving that
    year (NaN once their fate is not settled, i.e. after horizon - settle)."""
    pat, kid = tables["patients"], tables["kidneys"]
    n_years = int(np.ceil(params.horizon))
    kid_year = np.floor(kid.arrival.values).astype(int)
    pat_year = np.floor(pat.arrival.values).astype(int)
    used = kid.outcome.values == "transplanted"
    rec_arrival = np.full(len(kid), np.nan)
    rec_arrival[used] = pat.arrival.values[kid.recipient_id.values[used].astype(int)]
    wait = kid.arrival.values - rec_arrival
    rows = []
    for y in range(n_years):
        k = kid_year == y
        row = {"year": y,
               "factor_safe": inst.factor_safe[y] if inst is not None and inst.factor_safe is not None else 1.0,
               "factor_risky": inst.factor_risky[y] if inst is not None and inst.factor_risky is not None else 1.0,
               "list_size": int(((pat.arrival.values <= y) & (pat.end.values > y)).sum())}
        for o in ORGANS:
            mine = k & (kid.organ_type.values == o)
            row[f"n_{o}"] = int(mine.sum())
            row[f"discard_{o}"] = mean_or_nan(~used[mine])
        row["wait_safe"] = mean_or_nan(wait[k & used & (kid.organ_type.values == "safe")])
        settled = y + 1 <= params.horizon - settle
        arrived = pat_year == y
        row["welfare_all"] = mean_or_nan(pat.utility.values[arrived]) if settled else np.nan
        for t in params.patient_types:
            mine = arrived & (pat.patient_type.values == t.name)
            row[f"welfare_{t.name}"] = mean_or_nan(pat.utility.values[mine]) if settled else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def mean_ci(values):
    """(mean, half-width of the 95% CI, n) of the non-NaN values.
    Student t, because we usually have only a few seeds. CI is NaN if n < 2."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, 0
    if n == 1:
        return v[0], np.nan, 1
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return v.mean(), half, n


def aggregate(summaries):
    """Mean and 95% CI over seeds: a DataFrame, one row per measure (mean, ci95, n)."""
    rows = {key: mean_ci([s[key] for s in summaries]) for key in summaries[0]}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "ci95", "n"])


def compare(summaries_a, summaries_b):
    """Paired difference B - A (e.g. mechanism B against baseline A), seed by seed.
    Both lists must come from the same seeds, in the same order. Same layout as aggregate()."""
    assert len(summaries_a) == len(summaries_b), "need the same seeds for A and B"
    rows = {key: mean_ci([b[key] - a[key] for a, b in zip(summaries_a, summaries_b)])
            for key in summaries_a[0]}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "ci95", "n"])
