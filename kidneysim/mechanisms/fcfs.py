"""First come, first served (US baseline)."""
from .base import Mechanism


class FCFS(Mechanism):
    def order(self, kidney, waiting, instance, time):
        # patients are indexed by arrival, so the oldest come first
        return waiting
