"""FCFS for the first q patients, then the rest of the list in random order (Ignacia's proposal).

q = fcfs_share * expiry_rounds: a fraction f of the offer budget (epsilon * lambda_p patients),
so f = 1 is FCFS (the kidney expires before the random part is reached) and f = 0 a random order.
The random order must be the same for the same kidney and patients whatever the policies
(common random numbers), so it is not drawn from a random stream: each (kidney, patient) pair
gets a fixed pseudo-random key from a mixing hash, and the rest of the list is sorted by it.
random_batch_size = L: the FCFS part is offered one patient per round, the random part L patients per
round (the first acceptor of a round in that order wins, as in batch.py); L = 1 (default) is unchanged.
Idea from Arnaud's lottery mechanism (FCFS for m positions, then a random order L at a time).
"""
import numpy as np
from .fcfs import FCFS


def pair_key(kidney, patients):
    """Pseudo-random uint64 per (kidney, patient), fixed (MurmurHash3's 64-bit finalizer): a plain
    linear hash would only rotate the same order from one kidney to the next."""
    x = (np.uint64(kidney) << np.uint64(32)) ^ np.asarray(patients, np.uint64)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xFF51AFD7ED558CCD)
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xC4CEB9FE1A85EC53)
        x ^= x >> np.uint64(33)
    return x


class FCFSThenRandom(FCFS):
    def __init__(self, params):
        super().__init__(params)
        self.q = int(round(params.fcfs_share * params.expiry_rounds))
        self.L = max(1, int(params.random_batch_size))

    def order(self, kidney, waiting, instance, time):
        head, rest = waiting[:self.q], waiting[self.q:]
        return np.concatenate([head, rest[np.argsort(pair_key(kidney, rest), kind="stable")]])

    def rounds(self, n):
        """One patient per round in the FCFS part, then L per round."""
        position = np.arange(n)
        return np.where(position < self.q, position, self.q + (position - self.q) // self.L)
