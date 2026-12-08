"""Swiss batch: each round, the kidney is offered to k patients at once (params.batch_size).

Same order as FCFS. The engine counts rounds: candidates 0..k-1 form round 0, k..2k-1 round 1,
and d = round index, so a kidney deteriorates per round of k offers, not per patient; it expires
after expiry_rounds rounds, i.e. up to k * expiry_rounds patients asked. The first acceptor in
list order wins, so priority is kept among those who accept. With k = 1 this is exactly FCFS.
"""
from .fcfs import FCFS


class Batch(FCFS):
    def __init__(self, params):
        super().__init__(params)
        self.batch_size = int(params.batch_size)
