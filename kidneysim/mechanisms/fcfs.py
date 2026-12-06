"""First come, first served (US baseline)."""
from .base import Mechanism


class FCFS(Mechanism):
    # the order looks only at arrival, never at the type: what a patient is offered depends
    # on the wait alone (Bellman may then pool every type's offers)
    type_blind = True

    def order(self, kidney, waiting, instance, time):
        # patients are indexed by arrival, so the oldest come first
        return waiting
