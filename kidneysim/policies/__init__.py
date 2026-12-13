"""Patient policies, picked by name from the YAML."""
from .fixed import accept_all, safe_only
from .threshold import LearnedThreshold
from .qlearning import QLearning
from .qlearning_best_response import QLearning as BestResponseQLearning
from .bandit import ThresholdBandit
from .value_network import ValueNetwork, shared_value_network

POLICIES = {
    "accept_all": accept_all,
    "safe_only": safe_only,
    "learned": lambda j, p: LearnedThreshold(j, p, start="accept_all"),
    "learned_selective": lambda j, p: LearnedThreshold(j, p, start="refuse_all"),
    "qlearning": lambda j, p: qlearning(j, p, start="accept_all"),
    "qlearning_selective": lambda j, p: qlearning(j, p, start="refuse_all"),
    "bandit": lambda j, p: ThresholdBandit(j, p, start="accept_all"),
    "bandit_selective": lambda j, p: ThresholdBandit(j, p, start="refuse_all"),
    "value_network": lambda j, p: ValueNetwork(j, p, start="accept_all"),
    "value_network_selective": lambda j, p: ValueNetwork(j, p, start="refuse_all"),
    "value_network_shared": shared_value_network("accept_all"),               # one network, all types
    "value_network_shared_selective": shared_value_network("refuse_all"),
}


def qlearning(j, params, start):
    """Our Q(lambda = 1) (qlearning_target greedy_path) or Arnaud's best-response Q-learning."""
    if params.qlearning_target == "greedy_path":
        return QLearning(j, params, start=start)
    if params.qlearning_target != "best_response":
        raise ValueError(f"unknown qlearning_target {params.qlearning_target!r}")
    if params.explorers > 0 or params.random_declines > 0:
        raise ValueError("best_response explores by itself (Arnaud's defaults): keep explorers and "
                         "random_declines at 0")
    return BestResponseQLearning(j, params, start=start)


def make_policies(params):
    """One policy per patient type. A type can override the default policy."""
    return [POLICIES[t.policy or params.policy](j, params)
            for j, t in enumerate(params.patient_types)]
