"""Swiss batch: each round, the kidney is offered to k patients at the same time.

Same order as FCFS (longest wait first). The engine handles the rounds: candidates
0..k-1 form round 0, k..2k-1 round 1, and so on; d = round index, so a kidney loses
quality per ROUND (time), not per patient. The first acceptor in list order wins, so
priority among patients who accept is kept. With k = 1 this is exactly FCFS.
"""
from .fcfs import FCFS


class Batch(FCFS):
    def __init__(self, params):
        super().__init__(params)
        self.batch_size = int(params.batch_size)
