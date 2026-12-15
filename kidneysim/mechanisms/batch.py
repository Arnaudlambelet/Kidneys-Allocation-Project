"""Batch: each round offers the kidney to k patients at once (params.batch_size); k = 1 is FCFS."""
from .fcfs import FCFS


class Batch(FCFS):
    def __init__(self, params):
        super().__init__(params)
        self.batch_size = int(params.batch_size)
