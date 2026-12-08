"""Which offers of the log a patient could really have taken."""
import numpy as np


def available_offers(raw):
    """Bool mask over the offers log: False for an offer made in the same round as the kidney's
    winner but further down the order (batch mechanisms, k > 1): even by accepting, that patient
    would not have got the kidney. With one patient per round every logged offer is available."""
    o = raw["offers"]
    recipient = raw["kidneys"]["recipient"]
    winner = o["patient"] == recipient[o["kidney"]]
    winner_d = np.full(len(recipient), -1)
    winner_position = np.full(len(recipient), np.inf)
    winner_d[o["kidney"][winner]] = o["d"][winner]
    winner_position[o["kidney"][winner]] = o["position"][winner]
    return ~((o["d"] == winner_d[o["kidney"]]) & (o["position"] > winner_position[o["kidney"]]))
