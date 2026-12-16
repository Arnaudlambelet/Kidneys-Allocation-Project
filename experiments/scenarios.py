"""One cell: train a learner under a mechanism in one market, evaluate it on 5 worlds, run the equilibrium checks.
    python experiments/scenarios.py --eps 0.1 --eta-paper 1 --mechanism pi --agent best_response_q --out report_A"""
import argparse
import pickle
import glob
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
sys.path.insert(0, ".")
from kidneysim.config import load_config
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.training import train
from kidneysim.output import recorded_output, save_result, make_tables
from kidneysim.metrics import aggregate, summarize
from kidneysim.training import evaluate
from kidneysim.diagnostics import (environment_batch, small_group_deviation, probe_grid,
                                   acceptance_boundary, deviation_test, path_weights, decision_agreement,
                                   learned_rule)
from kidneysim.policies.bellman import best_response, offer_data
from kidneysim.mechanisms.base import Mechanism
from kidneysim.theory import level0_fluid_values, level0_profile
from kidneysim.policies.base import Policy

# name -> (registry name, parameters, hours per round of this mechanism or None for the default c)
# The 7 mechanisms of the report, in its order: name -> (registry name, parameters, hours per round or None for
# the default c). batch takes its size from --batch-size (label batch<k>); lottery: the first --lottery-m
# patients in FCFS order, then random order (label lottery_<m>); random_order: random order from the first offer.
MECHANISMS = {"fcfs": ("fcfs", {}, None), "batch": ("batch", {}, None), "oracle": ("oracle", {}, None),
              "predictor": ("predictor", {}, None), "pi": ("pi", {}, None),
              "random_order": ("fcfs_then_random", {"fcfs_share": 0.0}, None),
              "lottery": ("fcfs_then_random", {}, None)}
# The 4 learners of the report: agent -> (policy from "accept every risky kidney", policy from "refuse every
# risky kidney", Q-learning target). tabular_q and best_response_q are kidneysim/policies/qlearning.py and
# qlearning_best_response.py (which has its own exploration).
AGENTS = {"tabular_q": ("qlearning", "qlearning_selective", "greedy_path"),
          "value_network": ("value_network", "value_network_selective", "greedy_path"),
          "bandit": ("bandit", "bandit_selective", "greedy_path"),
          "best_response_q": ("qlearning", "qlearning_selective", "best_response")}
WAITS = [0.0, 0.4, 0.8, 1.2, 1.6]     # waits (years) where the acceptance boundary is printed
RULE_WAITS = np.round(np.arange(0.0, 3.01, 0.25), 2)   # waits (years) where the learned rule is logged
ENV_SEEDS = [2000, 2001, 2002, 2003]
EVAL_SEEDS = list(range(5))

parser = argparse.ArgumentParser()
expiry = parser.add_mutually_exclusive_group()
expiry.add_argument("--cit-max", type=float, default=None, help="hours (default 125 = epsilon 0.46)")
expiry.add_argument("--eps", type=float, default=None, help="AJQ's epsilon: expiry after eps * lambda_p rounds")
parser.add_argument("--eta-paper", type=float, default=1.0, help="quality lost per mass 1 of declines")
parser.add_argument("--mechanism", choices=list(MECHANISMS), default="fcfs")
parser.add_argument("--lottery-m", type=int, default=10, help="lottery: patients asked in FCFS order first")
parser.add_argument("--batch-size", type=int, default=10, help="batch: patients offered a kidney at once")
parser.add_argument("--frozen-from", default=None,
                    help="no learning: the policies saved by the cell with the same arguments under this mechanism "
                         "label (e.g. fcfs, lottery_10, batch10), evaluated under --mechanism")
parser.add_argument("--mechanism-from", default=None,
                    help="a learning mechanism (the predictor) saved by this cell of results/<out>/mechanisms "
                         "(file name without .pkl), frozen: it no longer learns, the patients do")
parser.add_argument("--no-checks", action="store_true", help="skip the small-group and whole-type checks")
parser.add_argument("--random-batch-size", type=int, default=1,
                    help="lottery / random_order: patients asked per round in the random part (L)")
parser.add_argument("--start", choices=["accept", "refuse"], default="accept")
parser.add_argument("--sr", type=float, default=None, help="s + r, kidneys per patient")
parser.add_argument("--risky-share", type=float, default=None, help="r / (s + r)")
parser.add_argument("--unhealthy-share", type=float, default=None)
parser.add_argument("--delta-unhealthy", type=float, default=None)
parser.add_argument("--nu-unhealthy", type=float, default=None)
parser.add_argument("--nu-spread", type=float, default=None, help="both types")
parser.add_argument("--scale", type=float, default=None, help="patients per year")
parser.add_argument("--kidney-rate-sd", type=float, default=0.0, help="sd of the log of the yearly supply factor")
parser.add_argument("--kidney-rate-mode", choices=["independent", "mix"], default="independent")
parser.add_argument("--kidney-rate-ar", type=float, default=0.0, help="AR(1) correlation between years")
parser.add_argument("--patient-share-sd", type=float, default=0.0,
                    help="sd of the log of each patient type's yearly share factor (0 = constant mix)")
parser.add_argument("--agent", choices=list(AGENTS), default="best_response_q")
parser.add_argument("--train-seed", type=int, default=1000)
parser.add_argument("--explorers", type=float, default=None)
parser.add_argument("--decision-noise", type=float, default=0.0, help="sigma, training and evaluation")
parser.add_argument("--explorers-from", choices=["usual_wait", "arrival"], default="usual_wait")
parser.add_argument("--explorers-decay", type=float, default=None, help="default base.yaml (0.8)")
parser.add_argument("--random-declines", type=float, default=0.0,
                    help="qlearning: P(random decline) in round 1, x random_declines_decay (0.7) per round")
parser.add_argument("--per-round", type=int, default=2)
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--no-early-stop", action="store_true",
                    help="train exactly --rounds rounds; outcomes of every round's training worlds go to "
                         "results/<out>/rounds/")
parser.add_argument("--bandit-learning-rate", type=float, default=None)
parser.add_argument("--bandit-algorithm", choices=["hedge", "exp3"], default="hedge")
parser.add_argument("--abo-rule", choices=["off", "identical", "compatible"], default="off")
parser.add_argument("--crossmatch", action="store_true", help="a pair needs a negative crossmatch")
parser.add_argument("--permissible", action="store_true", help="identical: cPRA >= 0.98 get any compatible kidney")
parser.add_argument("--patient-blood", choices=["list", "donor"], default="list",
                    help="patients' blood groups: waiting-list shares (default) or the donor shares")
parser.add_argument("--out", default="scenarios", help="results/<out>/")
parser.add_argument("--summary", action="store_true", help="merge the saved cells")
parser.add_argument("--cells", nargs="+", default=["cit*", "eps*"], help="--summary: cell name patterns")
parser.add_argument("--summary-name", default="scenarios_summary")
args = parser.parse_args()
args.qlearning_target = AGENTS[args.agent][2]
if args.eps is None and args.cit_max is None:
    args.cit_max = 125.0
LEVEL1 = load_config("configs/level1.yaml")
DEFAULTS = {"sr": (LEVEL1.lambda_s + LEVEL1.lambda_r) / LEVEL1.lambda_p,
            "risky_share": LEVEL1.lambda_r / (LEVEL1.lambda_s + LEVEL1.lambda_r),
            "unhealthy_share": LEVEL1.patient_types[1].share,
            "delta_unhealthy": LEVEL1.patient_types[1].delta, "nu_unhealthy": LEVEL1.patient_types[1].nu,
            "nu_spread": LEVEL1.patient_types[0].nu_spread, "scale": LEVEL1.lambda_p}
SHORT = {"sr": "sr", "risky_share": "risky", "unhealthy_share": "unhealthy", "delta_unhealthy": "delta_u",
         "nu_unhealthy": "nu_u", "nu_spread": "nuspread", "scale": "scale"}
# the sensitivity values of this cell, and the ones that differ from level1.yaml (shown in the name)
SETTING = {k: getattr(args, k) for k in DEFAULTS}
CHANGED = {k: v for k, v in SETTING.items() if v is not None and not np.isclose(v, DEFAULTS[k])}
SETTING = {k: DEFAULTS[k] if v is None else v for k, v in SETTING.items()}
# training of the agent; in the name only when not the default
EXPLORERS = args.explorers if args.explorers is not None else (0.05 if args.agent == "bandit" else 0.0)
TRAINING = {"train_seed": args.train_seed, "explorers": EXPLORERS, "per_round": args.per_round,
            "max_rounds": args.rounds, "bandit_learning_rate": args.bandit_learning_rate or LEVEL1.bandit_learning_rate,
            "bandit_algorithm": args.bandit_algorithm, "decision_noise": args.decision_noise,
            "random_declines": args.random_declines, "explorers_from": args.explorers_from,
            "explorers_decay": args.explorers_decay if args.explorers_decay is not None else LEVEL1.explorers_decay}
TRAINING_DEFAULTS = {"train_seed": 1000, "explorers": 0.05 if args.agent == "bandit" else 0.0, "per_round": 2,
                     "max_rounds": 30, "bandit_learning_rate": LEVEL1.bandit_learning_rate, "bandit_algorithm": "hedge",
                     "decision_noise": 0.0, "random_declines": 0.0,
                     "explorers_from": "usual_wait", "explorers_decay": LEVEL1.explorers_decay}
TRAINING_SHORT = {"train_seed": "train", "explorers": "expl", "per_round": "perround", "max_rounds": "rounds",
                  "bandit_learning_rate": "lr", "bandit_algorithm": "", "decision_noise": "noise",
                  "random_declines": "rdecl", "explorers_from": "", "explorers_decay": "edecay"}
LABEL = ((f"lottery_{args.lottery_m}" if args.mechanism == "lottery" else
          f"batch{args.batch_size}" if args.mechanism == "batch" else args.mechanism)
         + (f"_L{args.random_batch_size}" if args.random_batch_size != 1 else ""))
EXPIRY = f"cit{args.cit_max:g}" if args.eps is None else f"eps{args.eps:g}"


def cell_name(label):
    """Name of the cell with this run's arguments under the mechanism label `label`."""
    return (f"{EXPIRY}_eta{args.eta_paper:g}_{label}" + ("_refuse" if args.start == "refuse" else "")
            + "".join(f"_{SHORT[k]}{v:g}" for k, v in CHANGED.items())
            + ("" if args.abo_rule == "off" else f"_abo-{args.abo_rule}") + ("_crossmatch" if args.crossmatch else "")
            + ("_permissible" if args.permissible else "") + ("_pbdonor" if args.patient_blood == "donor" else "")
            + f"_{args.agent}"
            + "".join(f"_{TRAINING_SHORT[k]}{v:g}" if isinstance(v, (int, float)) else f"_{v}"
                      for k, v in TRAINING.items() if v != TRAINING_DEFAULTS[k]))


CELL = (cell_name(LABEL) + (f"_frozen_{args.frozen_from}" if args.frozen_from else "")
        + (f"_mechanism_from_{args.mechanism_from}" if args.mechanism_from else ""))
SUPPLY = {"kidney_rate_sd": args.kidney_rate_sd, "kidney_rate_mode": args.kidney_rate_mode,
          "kidney_rate_ar": args.kidney_rate_ar, "patient_share_sd": args.patient_share_sd}
SUPPLY_DEFAULTS = {"kidney_rate_sd": 0.0, "kidney_rate_mode": "independent", "kidney_rate_ar": 0.0,
                   "patient_share_sd": 0.0}
# yearly variability: the same suffix on every cell of a run, also on the policies a frozen cell reads
VARIABILITY = ((f"_supply{args.kidney_rate_sd:g}" + ("_mix" if args.kidney_rate_mode == "mix" else "")
                + (f"_ar{args.kidney_rate_ar:g}" if args.kidney_rate_ar else "")) if args.kidney_rate_sd > 0 else "")
VARIABILITY += f"_patients{args.patient_share_sd:g}" if args.patient_share_sd > 0 else ""
CELL += VARIABILITY
OUT = Path("results") / args.out


def make_params():
    """level1.yaml with expiry and deterioration written in hours, for this cell's mechanism, start
    and sensitivity values. The YAML is saved next to the results, then read by load_config (which
    converts the hours)."""
    base = LEVEL1
    with open("configs/level1.yaml", encoding="utf-8") as f:
        level = yaml.safe_load(f)
    level.pop("eta")       # given per hour (--cit-max) or per round (--eps) below
    name, settings, hours_per_round = MECHANISMS[args.mechanism]
    level.update(settings)
    if args.mechanism == "batch":
        level["batch_size"] = args.batch_size
    if args.random_batch_size != 1:
        level["random_batch_size"] = args.random_batch_size
    lambda_p = SETTING["scale"]
    if "scale" in CHANGED:       # s = lambda_s / lambda_p and r = lambda_r / lambda_p kept
        level.update({"lambda_p": float(lambda_p), "lambda_s": float(base.lambda_s * lambda_p / base.lambda_p),
                      "lambda_r": float(base.lambda_r * lambda_p / base.lambda_p)})
    if args.eps is None:
        level.update({"cit_max": args.cit_max,
                      "quality_loss_per_hour": args.eta_paper / lambda_p / base.cit_per_round})
    else:
        level.update({"expiry_rounds": int(round(args.eps * lambda_p)), "eta": args.eta_paper / lambda_p})
    level.update({"mechanism": name, "policy": AGENTS[args.agent][0 if args.start == "accept" else 1],
                  "explorers": EXPLORERS, "decision_noise": args.decision_noise, "random_declines": args.random_declines,
                  "explorers_from": args.explorers_from, "explorers_decay": TRAINING["explorers_decay"],
                  "qlearning_target": args.qlearning_target,
                  "bandit_algorithm": args.bandit_algorithm,
                  "bandit_learning_rate": TRAINING["bandit_learning_rate"], **SUPPLY})
    if args.abo_rule != "off" or args.crossmatch:
        level.update({"abo_rule": args.abo_rule, "crossmatch": args.crossmatch,
                      "permissible_for_highly_sensitized": args.permissible})
    if args.patient_blood == "donor":
        level["patient_blood_groups"] = dict(base.kidney_blood_groups)
    if hours_per_round is not None:
        level["cit_per_round_by_mechanism"] = {name: hours_per_round}
    if "sr" in CHANGED or "risky_share" in CHANGED:
        kidneys = SETTING["sr"] * lambda_p
        level["lambda_s"] = float(kidneys * (1 - SETTING["risky_share"]))
        level["lambda_r"] = float(kidneys * SETTING["risky_share"])
    if "unhealthy_share" in CHANGED:
        level["patient_types"][0]["share"] = float(1 - SETTING["unhealthy_share"])
        level["patient_types"][1]["share"] = float(SETTING["unhealthy_share"])
    if "delta_unhealthy" in CHANGED:
        level["patient_types"][1]["delta"] = float(SETTING["delta_unhealthy"])
    if "nu_unhealthy" in CHANGED:
        level["patient_types"][1]["nu"] = float(SETTING["nu_unhealthy"])
    if "nu_spread" in CHANGED:
        for t in level["patient_types"]:
            t["nu_spread"] = float(SETTING["nu_spread"])
    path = OUT / "configs" / f"{CELL}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(level, sort_keys=False), encoding="utf-8")
    if args.mechanism == "lottery":
        # fcfs_then_random puts fcfs_share * expiry_rounds patients first: choose the share giving m
        expiry = load_config(str(path)).expiry_rounds
        if args.lottery_m > expiry:
            raise ValueError(f"--lottery-m {args.lottery_m} exceeds the offer budget ({expiry} rounds)")
        level["fcfs_share"] = args.lottery_m / expiry
        path.write_text(yaml.safe_dump(level, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def boundary_hours(policy, p, j):
    """CIT (hours) of the most declined safe and risky kidney the policy accepts at WAITS
    (NaN: refuses even a fresh one)."""
    grid = probe_grid(p, j, waits=np.array(WAITS) + 0.025, d=np.arange(0, p.expiry_rounds + 1))
    table = acceptance_boundary(policy, grid)
    hours = lambda d: [p.cit_base + p.cit_per_round * x if x >= 0 else np.nan for x in d]
    return hours(table["safe"].values), hours(table["risky"].values)


class Frozen(Policy):
    """A trained policy that no longer learns (naive planner): it decides as in evaluation, its update
    does nothing and it never changes; anything else (Pi's declarations, the rule's tables) is read
    from the trained policy."""

    def __init__(self, policy):
        self.policy = policy
        self.policy.set_mode("eval")

    def __getattr__(self, name):
        return getattr(self.__dict__["policy"], name)

    def decide(self, obs, rng):
        return self.policy.decide(obs, rng)

    def set_mode(self, mode):
        pass

    def update(self, batch):
        pass

    def state(self):
        return {}

    def changed(self, old_state):
        return False


ROUNDS_LOG = []    # --no-early-stop: one row per training round
CELL_PARAMS = []   # the cell's parameters, for log_round


def log_round(r, batch, policies):
    """One row per training round: outcomes of the round's training worlds (what the patients did while
    learning), then the rule after the round's update: frontier d*(wait) and value of waiting per type, and
    the mean |change| of that value since the previous round (NaN for the bandit, which has no value)."""
    p = CELL_PARAMS[0]
    runs = [summarize(make_tables(raw, inst, p), p) for inst, raw in batch]
    entry = {"round": r + 1}
    for key in ["welfare_all", "welfare_healthy", "welfare_unhealthy", "discard_risky", "wait_safe", "wait_risky"]:
        entry[key] = float(np.nanmean([run.get(key, np.nan) for run in runs]))
    for j, t in enumerate(p.patient_types):
        policies[j].set_mode("eval")                 # the rule itself, without training exploration
        rule = learned_rule(policies[j], p, j, t.name, RULE_WAITS)
        policies[j].set_mode("train")
        values = np.array([rule[f"value_{t.name}_{w:g}"] for w in RULE_WAITS])
        previous = ROUNDS_LOG[-1][f"values_{t.name}"] if ROUNDS_LOG else np.full(len(values), np.nan)
        entry[f"mean_abs_dV_{t.name}"] = float(np.mean(np.abs(values - previous)))
        entry.update({k: v for k, v in rule.items() if k.startswith(("frontier_", "refuses_"))})
        entry[f"values_{t.name}"] = values
    ROUNDS_LOG.append(entry)


def run_cell():
    started = time.time()
    p = make_params()
    CELL_PARAMS.append(p)
    mech = make_mechanism(p)
    if args.mechanism_from:
        # the mechanism trained in another cell, frozen: same models, no more learning, no exploration
        with open(OUT / "mechanisms" / f"{args.mechanism_from}.pkl", "rb") as f:
            mech = pickle.load(f)
        mech.params = p
        mech.mode = "eval"
        mech.update = lambda batch: None
        mech.set_mode = lambda mode: None
        mech.next_round_scores = []                  # scores of its own training (saved by that cell)
        print(f"mechanism frozen from {args.mechanism_from}")
    if args.frozen_from:
        source = OUT / "policies" / f"{cell_name(args.frozen_from)}{VARIABILITY}.pkl"
        with open(source, "rb") as f:
            pols = [Frozen(pol) for pol in pickle.load(f)]
        print(f"frozen policies from {source.name} (trained under {args.frozen_from}), evaluated under {LABEL}")
    else:
        pols = make_policies(p)
    print(f"cell {CELL}: s + r {SETTING['sr']:g}, r / (s + r) {SETTING['risky_share']:g}, unhealthy share "
          f"{SETTING['unhealthy_share']:g}")
    print(f"mechanism {p.mechanism}" + (f" (first {mech.q} patients in FCFS order)" if p.mechanism == "fcfs_then_random"
                                        else "") + f", batch size {mech.batch_size}, {p.cit_per_round:g} h per round, "
          f"expiry after {p.expiry_rounds} rounds (CIT {p.cit_base + p.cit_per_round * p.expiry_rounds:g} h), "
          f"eta {p.eta:.5f} per round, {p.lambda_p:g} patients/year")
    if args.frozen_from and type(mech).update is Mechanism.update:
        history = []                     # nothing learns: no training rounds
        mech.set_mode("eval")
    else:                                # (frozen policies: only a learning mechanism, the predictor, trains)
        history = train(p, mech, pols, rounds=args.rounds, per_round=args.per_round, seed=args.train_seed,
                        min_rounds=args.rounds if args.no_early_stop else 8,
                        on_round=log_round if args.no_early_stop else None)
    converged = len(history) < args.rounds
    if not args.frozen_from:
        path = OUT / "policies" / f"{CELL}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(pols, f)
    if type(mech).update is not Mechanism.update and not args.mechanism_from:
        path = OUT / "mechanisms" / f"{CELL}.pkl"      # a learning mechanism: kept for --mechanism-from
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(mech, f)
    biased = bool(mech.offers_depend_on_decisions or mech.excludes_risky_decliners)
    print(f"{args.agent}, start {args.start}, training seed {args.train_seed}, explorers {EXPLORERS:g}, "
          f"{args.per_round} worlds per round: {'stopped after' if converged else 'did not converge within'} "
          f"{len(history)} rounds" + ("  (biased targets under this mechanism)" if biased else ""))
    if getattr(mech, "next_round_scores", None):
        # the predictor's models scored on the next training round's offers (held out in time)
        scores = pd.DataFrame(mech.next_round_scores)
        save_result(CELL, "Predictor, scored on the next round's offers:\n" + scores.round(3).to_string(index=False)
                    + "\n", script=f"{args.out}/predictor", table=scores)
        last = scores[scores["round"] == scores["round"].max()]
        print("predictor on the next round's offers, last round: " + "; ".join(
            f"type {r.patient_type} {'risky' if r.risky else 'safe'} AUC {r.auc:.3f} accuracy {r.accuracy:.3f} "
            f"Brier {r.brier:.3f}" for r in last.itertuples()))
    years = []
    summaries = evaluate(p, mech, pols, EVAL_SEEDS, yearly=years)
    o = aggregate(summaries)["mean"].to_dict()
    discards = [run["discard_risky"] for run in summaries]
    congested = np.array(discards) > 0.5
    regime = "congested" if congested.all() else ("bistable" if congested.any() else "uncongested")
    print(f"regime {regime} (risky discarded per world: {', '.join(f'{x:.2f}' for x in discards)})")
    print(f"CIT of transplanted kidneys: mean {o['cit_transplanted_mean']:.1f} h, median "
          f"{o['cit_transplanted_median']:.1f} h, 90th percentile {o['cit_transplanted_q90']:.1f} h")
    print(f"T_safe {o['wait_safe']:.3f}  T_risky {o['wait_risky']:.3f}  risky discarded "
          f"{100 * o['discard_risky']:.1f}%  all discarded {100 * o['discard_all']:.1f}%  kappa of risky "
          f"{o['kappa_risky']:.3f}  welfare healthy {o['welfare_healthy']:.3f}, unhealthy {o['welfare_unhealthy']:.3f}")

    row = {"cell": CELL, "frozen_from": args.frozen_from or "", "batch_size": mech.batch_size,
           "lottery_m": mech.q if p.mechanism == "fcfs_then_random" else np.nan, "cit_max": args.cit_max, "eps": args.eps, "eta_paper": args.eta_paper, "mechanism": LABEL,
           "agent": args.agent, "qlearning_target": args.qlearning_target, "start": args.start, **SETTING, **SUPPLY,
           **TRAINING, "biased_targets": biased,
           "abo_rule": args.abo_rule, "crossmatch": args.crossmatch, "permissible": args.permissible,
           "patient_blood": args.patient_blood,
           "hours_per_round": p.cit_per_round, "expiry_rounds": p.expiry_rounds, "eta_per_round": p.eta,
           "rounds": len(history), "converged": converged, "regime": regime,
           "discards_per_world": " ".join(f"{x:.2f}" for x in discards)}
    row.update({k: v for k, v in o.items() if k.startswith(("cit_", "wait_", "discard_", "kappa_", "welfare_",
                                                             "share_transplanted_", "risky_to_", "rounds_",
                                                             "n_expired", "n_exhausted", "n_discarded",
                                                             "recipient_rank_", "share_lottery", "gap_",
                                                             "offers_per_kidney", "o_kidneys"))})
    for j, t in enumerate(p.patient_types):
        rule = learned_rule(pols[j], p, j, t.name, RULE_WAITS)
        row.update(rule)
        print(f"{t.name} rule: refuses a fresh risky kidney from wait {rule[f'refuses_fresh_risky_from_{t.name}']:g}; "
              "most declined risky kidney accepted (rounds) at waits " + ", ".join(
                  f"{w:g}: {rule[f'frontier_risky_{t.name}_{w:g}']:.0f}" for w in RULE_WAITS))
    if (p.eta == 0 and not CHANGED and not args.kidney_rate_sd and p.mechanism == "fcfs"
            and args.abo_rule == "off" and not args.crossmatch):
        # level 0 = AJQ Example 1: the profile played, and the simulated outcomes next to the fluid limit
        profile = level0_profile(o)
        row["ajq_profile"] = profile
        theory = level0_fluid_values(p)
        print(f"AJQ Example 1: the cell plays {profile}")
        for key in ["wait_safe", "wait_risky", "discard_risky", "welfare_healthy", "welfare_unhealthy"]:
            for name in ["eq1", "eq2"]:
                row[f"ajq_{name}_{key}"] = theory[name][key]
            print(f"  {key:<18} simulated {o[key]:.3f}   AJQ eq 1 {theory['eq1'][key]:.3f}   "
                  f"eq 2 {theory['eq2'][key]:.3f}")
    if args.no_checks:
        row["seconds"] = round(time.time() - started)
        print(f"checks skipped; wall time {row['seconds']} s")
        return row, pd.concat(years, ignore_index=True)
    # the offers log grows with the scale: one environment world above 500 patients/year
    batch = environment_batch(p, mech, pols, ENV_SEEDS if p.lambda_p <= 500 else ENV_SEEDS[:1])
    for j, t in enumerate(p.patient_types):
        # share of the risky offers shown to this type that were accepted (environment worlds)
        accepted = np.concatenate([raw["offers"]["accepted"][(inst.p_type[raw["offers"]["patient"]] == j)
                                                             & raw["offers"]["risky"]] for inst, raw in batch])
        row[f"risky_offers_accepted_{t.name}"] = float(accepted.mean()) if len(accepted) else np.nan
        print(f"{t.name}: {row[f'risky_offers_accepted_{t.name}']:.4f} of {len(accepted)} risky offers accepted")
    width = max(10, max(len(t.name) for t in p.patient_types) + 2)
    print(f"{'type':<{width}}{'small group, pooled BR':>24}   CIT boundary at waits {WAITS} (h; - = refuses a fresh one)")
    for j, t in enumerate(p.patient_types):
        pooled = best_response(batch, j, p, pooled=mech.type_blind, two_states=mech.excludes_risky_decliners)
        g = small_group_deviation(p, mech, pols, j, pooled, EVAL_SEEDS)
        # the whole type switches to the same rule (this also moves the environment)
        whole = deviation_test(p, mech, pols, j, pooled, EVAL_SEEDS).loc[f"welfare_{t.name}"]
        grid = probe_grid(p, j, d=np.arange(0, p.expiry_rounds + 1, 2))
        agree = decision_agreement(pols[j], pooled, grid, path_weights(offer_data(batch, j, p), grid)[0])
        safe, risky = boundary_hours(pols[j], p, j)
        text = lambda hours: "[" + ", ".join("-" if np.isnan(h) else f"{h:g}" for h in hours) + "]"
        print(f"{t.name:<{width}}{g['mean']:>+15.4f} +- {g['ci95']:.4f}   whole type {whole['mean']:+.4f} +- "
              f"{whole['ci95']:.4f}   pooled agreement {agree:.1%}   safe {text(safe)}  risky {text(risky)}")
        row.update({f"group_pooled_{t.name}": g["mean"], f"group_pooled_{t.name}_ci95": g["ci95"],
                    f"whole_type_pooled_{t.name}": whole["mean"], f"whole_type_pooled_{t.name}_ci95": whole["ci95"],
                    f"agree_pooled_on_path_{t.name}": agree})
        for w, s, r in zip(WAITS, safe, risky):
            row[f"boundary_safe_{t.name}_{w:g}"], row[f"boundary_risky_{t.name}_{w:g}"] = s, r
    row["seconds"] = round(time.time() - started)
    print(f"wall time {row['seconds']} s")
    return row, pd.concat(years, ignore_index=True)


def years_text(years, p):
    """Mean over the evaluation worlds per calendar year, and the worst year of each world after the warm-up."""
    mean = years.groupby("year").mean(numeric_only=True).drop(columns="seed")
    late = years[years.year >= p.warmup]
    worst = late.loc[late.groupby("seed")["factor_risky"].idxmin(), ["seed", "year", "factor_safe", "factor_risky",
                                                                     "discard_risky", "list_size"]]
    return ("Mean over the evaluation worlds, per calendar year (welfare: patients arriving that year):\n"
            + mean.round(3).to_string() + "\n\nYear of fewest risky kidneys in each world, after the warm-up:\n"
            + worst.round(3).to_string(index=False) + "\n")


SETTING_COLUMNS = (["expiry_in", "agent", "start"] + list(DEFAULTS) + list(SUPPLY)
                   + [k for k in TRAINING if k != "train_seed"])


def summary():
    """Merge the saved cells into one table (and the mean over training seeds into another)."""
    files = sorted({f for pattern in args.cells for f in glob.glob(str(OUT / f"{pattern}.csv"))
                    if not Path(f).stem.startswith(args.summary_name)})
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # cells saved before an option existed: its default
    old = {"start": "accept", "agent": "threshold", **DEFAULTS, **SUPPLY_DEFAULTS, **TRAINING_DEFAULTS, "explorers": np.nan}
    for column, value in old.items():
        t[column] = t[column] if column in t else value
    for column in ("recipient_rank_mean", "share_lottery", "whole_type_pooled_unhealthy",
                   "agree_pooled_on_path_unhealthy"):          # measures added later
        t[column] = t[column] if column in t else np.nan
    t = t.fillna({k: v for k, v in old.items() if k != "explorers"})
    order = {m: i for i, m in enumerate(["fcfs", "batch10", "oracle", "predictor", "pi", "random_order", "lottery_10"])}
    t["eps"] = t["eps"] if "eps" in t else np.nan
    t["expiry_in"] = np.where(t["eps"].isna(), "CIT hours", "eps (AJQ units)")
    groups = SETTING_COLUMNS
    t["explorers"] = t["explorers"].fillna(-1)               # pandas groupby drops NaN keys
    t = t.sort_values(groups + ["cit_max", "eps", "eta_paper", "mechanism", "train_seed"],
                      key=lambda c: c.map(lambda m: order.get(m, len(order))) if c.name == "mechanism" else c)
    t = t.reset_index(drop=True)
    print(f"Scenario grid: {len(t)} cells from {', '.join(args.cells)} in {OUT}. Placeholders: t0 = 10 h, c = 0.5 h "
          f"per round; CIT limit 125 h = epsilon 0.46. 5 evaluation worlds (seeds 0-4) for every "
          f"cell. lottery_<m>: the first m patients in FCFS order, then random (_L<k>: k patients per round in the random part). rank: mean recipient rank (patients who arrived before the recipient and were still waiting). One block per agent, start, "
          f"sensitivity and training setting (level1.yaml: " + ", ".join(f"{k} {v:g}" for k, v in DEFAULTS.items()) + ").")
    print("CIT: transplanted kidneys (mean / median / 90th percentile, hours). small group: gain of a 3% group on the "
          "pooled best response, healthy / unhealthy (95% CI half-width of the unhealthy). boundary: CIT (h) of the most "
          f"declined risky kidney the unhealthy accept at waits {WAITS} (- = refuse even a fresh one); healthy "
          "boundaries are in the CSV. whole type: unhealthy gain when the whole type switches to the pooled best "
          "response; agree: on-path agreement of the unhealthy's rule with it on risky offers.")
    for key, block in t.groupby(groups, sort=False):
        print(f"\n=== " + ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in zip(groups, key))
              + f" ({len(block)} cells) ===")
        print_block(block)
    print("rnds with + : used every round without meeting the stopping rule; * = biased targets")
    return t


def by_setting(t):
    """Mean over training seeds of each setting: welfare, discards, small-group gain, and how many
    seeds converged, tipped or ended uncongested (the spread over seeds is the learner's own noise)."""
    keys = SETTING_COLUMNS + ["cit_max", "eps", "eta_paper", "mechanism"]
    t = t.assign(cit_max=t["cit_max"].fillna(-1), eps=t["eps"].fillna(-1))
    g = t.groupby(keys, sort=False)
    out = g.agg(seeds=("train_seed", "nunique"), converged=("converged", "sum"),
                uncongested=("regime", lambda r: int((r == "uncongested").sum())),
                welfare_healthy=("welfare_healthy", "mean"), welfare_unhealthy=("welfare_unhealthy", "mean"),
                welfare_unhealthy_min=("welfare_unhealthy", "min"), welfare_unhealthy_max=("welfare_unhealthy", "max"),
                welfare_all=("welfare_all", "mean"), discard_risky=("discard_risky", "mean"),
                cit_mean=("cit_transplanted_mean", "mean"), group_unhealthy=("group_pooled_unhealthy", "mean"),
                group_unhealthy_max=("group_pooled_unhealthy", "max"), seconds=("seconds", "mean"),
                rank=("recipient_rank_mean", "mean"), share_lottery=("share_lottery", "mean"),
                whole_unhealthy=("whole_type_pooled_unhealthy", "mean"),
                agree_pooled_unhealthy=("agree_pooled_on_path_unhealthy", "mean")).reset_index()
    print(f"\nMean over training seeds ({len(out)} settings). seeds: training seeds; conv / unc: how many converged / "
          f"ended uncongested; welfare unhealthy with [min, max] over seeds; small group: mean unhealthy gain (max).")
    for key, block in out.groupby(SETTING_COLUMNS, sort=False):
        print(f"\n=== " + ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}"
                                   for k, v in zip(SETTING_COLUMNS, key)) + " ===")
        print(f"{'expiry':>7}{'eta':>5}  {'mechanism':<16}{'seeds':>6}{'conv':>5}{'unc':>4}{'welfare h / u [min, max]':>34}"
              f"{'risky disc':>11}{'CIT':>6}{'rank':>6}{'small group (max)':>19}{'whole type':>11}{'agree':>7}{'s/cell':>7}")
        for _, r in block.iterrows():
            expiry = f"{r['cit_max']:g} h" if r["eps"] < 0 else f"{r['eps']:g}"
            print(f"{expiry:>7}{r['eta_paper']:>5g}  {r['mechanism']:<16}{r['seeds']:>6}{r['converged']:>5}{r['uncongested']:>4}"
                  f"{r['welfare_healthy']:>9.3f} / {r['welfare_unhealthy']:.3f} [{r['welfare_unhealthy_min']:.3f}, "
                  f"{r['welfare_unhealthy_max']:.3f}]{100 * r['discard_risky']:>10.1f}%{r['cit_mean']:>6.0f}{r['rank']:>6.1f}"
                  f"{r['group_unhealthy']:>+10.3f} ({r['group_unhealthy_max']:+.3f}){r['whole_unhealthy']:>+11.3f}"
                  f"{r['agree_pooled_unhealthy']:>7.0%}{r['seconds']:>7.0f}")
    return out


def print_block(t):
    """The rows of one start and sensitivity setting."""
    print(f"{'expiry':>7}{'eta':>5}  {'mechanism':<16}{'seed':>6}{'rnds':>5} {'regime':<12}{'CIT mean/med/q90':>18}"
          f"{'T_safe':>7}{'T_risky':>8}{'risky disc':>11}{'welfare':>15}{'rank':>6}{'small group':>22}{'whole type':>11}"
          f"{'agree':>7}  unhealthy boundary")
    for _, r in t.iterrows():
        rounds = f"{r['rounds']}{'' if r['converged'] else '+'}"
        cit = f"{r['cit_transplanted_mean']:.0f}/{r['cit_transplanted_median']:.0f}/{r['cit_transplanted_q90']:.0f}"
        bound = " ".join("-" if np.isnan(r[f"boundary_risky_unhealthy_{w:g}"]) else
                         f"{r[f'boundary_risky_unhealthy_{w:g}']:.0f}" for w in WAITS)
        expiry = f"{r['cit_max']:g} h" if np.isnan(r["eps"]) else f"{r['eps']:g}"
        mech = r["mechanism"] + ("*" if str(r.get("biased_targets")) == "True" else "")
        print(f"{expiry:>7}{r['eta_paper']:>5g}  {mech:<16}{r['train_seed']:>6.0f}{rounds:>5} {r['regime']:<12}{cit:>18}"
              f"{r['wait_safe']:>7.2f}{r['wait_risky']:>8.2f}{100 * r['discard_risky']:>10.1f}%"
              f"{r['welfare_healthy']:>8.3f} / {r['welfare_unhealthy']:.3f}{r.get('recipient_rank_mean', np.nan):>6.1f}"
              f"{r['group_pooled_healthy']:>+8.3f} / {r['group_pooled_unhealthy']:+.3f} +- "
              f"{r['group_pooled_unhealthy_ci95']:.3f}{r.get('whole_type_pooled_unhealthy', np.nan):>+11.3f}"
              f"{r.get('agree_pooled_on_path_unhealthy', np.nan):>7.0%}  {bound}")


if __name__ == "__main__" and args.summary:
    with recorded_output() as out:
        merged = summary()
    save_result(args.summary_name, out.text(), script=args.out, table=merged)
    with recorded_output() as out:
        settings = by_setting(merged)
    save_result(f"{args.summary_name}_by_setting", out.text(), script=args.out, table=settings)
elif __name__ == "__main__":
    if (OUT / f"{CELL}.csv").exists():
        print(f"{CELL}: already done ({OUT / CELL}.csv), skipped")
        sys.exit()
    with recorded_output() as out:
        row, years = run_cell()
    # the yearly table first: a cell counts as done once its main CSV exists
    if ROUNDS_LOG:
        rounds = pd.DataFrame(ROUNDS_LOG)
        rounds = rounds.drop(columns=[c for c in rounds if c.startswith("values_")])
        save_result(CELL, "Training worlds, per round:\n" + rounds.round(4).to_string(index=False) + "\n",
                    script=f"{args.out}/rounds", table=rounds)
    save_result(CELL, years_text(years, load_config(str(OUT / "configs" / f"{CELL}.yaml"))),
                script=f"{args.out}/years", table=years)
    save_result(CELL, out.text(), script=args.out, table=pd.DataFrame([row]))
