"""AJQ's Pi: safe kidneys FCFS to all, risky kidneys only to patients who never declined a risky one."""
import numpy as np
from .fcfs import FCFS


class Pi(FCFS):
    excludes_risky_decliners = True

    def start_world(self, params, policies):
        self.declined = None                   # who declined a risky kidney, in this world
        self.risky = False

    def order(self, kidney, waiting, instance, time):
        if self.declined is None:
            self.declined = np.zeros(len(instance.p_arrival), bool)
        self.risky = bool(instance.k_risky[kidney])
        return waiting[~self.declined[waiting]] if self.risky else waiting

    def view(self, patients):
        return {"eligible_risky": ~self.declined[patients]}

    def on_decline(self, patients, kidney, time):
        if self.risky:
            self.declined[patients] = True


class PiLiteral(Pi):
    """Risky kidneys only to the patients who never declined a safe kidney (the paper's wording)."""
    excludes_risky_decliners = False
    offers_depend_on_decisions = True

    def on_decline(self, patients, kidney, time):
        if not self.risky:
            self.declined[patients] = True
