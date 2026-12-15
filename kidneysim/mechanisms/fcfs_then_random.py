"""FCFS for the first q patients, then random order: the lottery (q = m) and random order (q = 0)."""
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
