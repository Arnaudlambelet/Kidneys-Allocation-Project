"""Patient policies, picked by name from the YAML."""
from .fixed import accept_all, safe_only
from .threshold import LearnedThreshold
from .qlearning import QLearning
from .bandit import ThresholdBandit

POLICIES = {
    "accept_all": accept_all,
    "safe_only": safe_only,
    "learned": lambda j, p: LearnedThreshold(j, p, start="accept_all"),
    "learned_selective": lambda j, p: LearnedThreshold(j, p, start="refuse_all"),
    "qlearning": lambda j, p: QLearning(j, p, start="accept_all"),
    "qlearning_selective": lambda j, p: QLearning(j, p, start="refuse_all"),
    "bandit": lambda j, p: ThresholdBandit(j, p, start="accept_all"),
    "bandit_selective": lambda j, p: ThresholdBandit(j, p, start="refuse_all"),
}


def make_policies(params):
    """One policy per patient type. A type can override the default policy."""
    return [POLICIES[t.policy or params.policy](j, params)
            for j, t in enumerate(params.patient_types)]
