"""Patient policies, picked by name from the YAML."""
from .fixed import accept_all, safe_only

POLICIES = {"accept_all": accept_all, "safe_only": safe_only}


def make_policies(params):
    """One policy per patient type. A type can override the default policy."""
    return [POLICIES[t.policy or params.policy]() for t in params.patient_types]
