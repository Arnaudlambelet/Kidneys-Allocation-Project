"""Rounds loop: simulate with frozen policies, update them, repeat until stable."""
import numpy as np
from .setting import make_instance
from .engine import simulate
from .output import make_tables
from .metrics import summarize, by_year


def train(params, mechanism, policies, rounds=30, per_round=2, seed=1000,
          patience=3, min_rounds=8, on_round=None, record_offers=False):
    """Learn between rounds. Stops when no policy changed its decision rule for
    `patience` rounds in a row (and at least `min_rounds` ran), or after `rounds` rounds.
    on_round(r, batch, policies) is called after each round (for printing).
    The offers log is recorded if record_offers or if a policy has needs_offers = True
    (it is large: about 2 million rows per world at 500 patients/year).
    Returns the state() of every policy after each round."""
    record_offers = record_offers or mechanism.needs_offers or any(pol.needs_offers for pol in policies)
    history, stable = [], 0
    for r in range(rounds):
        for pol in policies:
            pol.set_mode("train")
        mechanism.set_mode("train")
        batch = []
        for i in range(per_round):
            s = seed + r * per_round + i          # a new world every time
            inst = make_instance(params, s)
            raw = simulate(params, inst, mechanism, policies,
                           np.random.default_rng(s), record_offers=record_offers)
            batch.append((inst, raw))

        before = [pol.state() for pol in policies]
        for pol in policies:
            pol.update(batch)
        mechanism.update(batch)       # a learning mechanism (the predictor) adapts to the decisions
        # each policy says itself whether it changed, so fixed and learned types can be mixed
        changed = any(pol.changed(old) for pol, old in zip(policies, before))
        history.append([pol.state() for pol in policies])
        if on_round:
            on_round(r, batch, policies)

        stable = 0 if changed else stable + 1
        if stable >= patience and r + 1 >= min_rounds:
            break
    for pol in policies:
        pol.set_mode("eval")
    mechanism.set_mode("eval")
    return history


def evaluate(params, mechanism, policies, seeds, yearly=None):
    """Simulate each seed with frozen policies (eval mode); one metrics summary per seed.
    Use seeds not used in training, and the same seeds for everything you compare.
    yearly: a list to which the measures per calendar year of each seed are appended (metrics.by_year)."""
    for pol in policies:
        pol.set_mode("eval")
    mechanism.set_mode("eval")
    summaries = []
    for s in seeds:
        inst = make_instance(params, s)
        raw = simulate(params, inst, mechanism, policies, np.random.default_rng(s),
                       record_offers=False)
        tables = make_tables(raw, inst, params)
        summaries.append(summarize(tables, params))
        if yearly is not None:
            yearly.append(by_year(tables, params, inst).assign(seed=s))
    return summaries
