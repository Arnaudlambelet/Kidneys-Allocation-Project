"""Fixed rules, used to validate the simulator."""
from .base import Policy


class Fixed(Policy):
    """Always accept a safe kidney; accept a risky one only if accept_risky."""

    def __init__(self, accept_risky):
        self.accept_risky = accept_risky

    def decide(self, obs, rng):
        return ~obs["risky"] | self.accept_risky

    def state(self):
        return {"accept_risky": self.accept_risky}


def accept_all():
    return Fixed(accept_risky=True)


def safe_only():
    return Fixed(accept_risky=False)
