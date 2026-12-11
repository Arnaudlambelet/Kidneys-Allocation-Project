"""AJQ's offering policy Pi (Ashlagi, Jagadeesan & Qian 2025, Section 7.2).

Safe kidneys are offered FCFS to everybody. Risky kidneys are offered FCFS only to the patients
who have not declined a risky kidney yet: a patient who declines one is never offered a risky
kidney again (she still gets safe offers). The paper writes "risky organs are offered in sequence
to patients who have yet to decline a SAFE organ"; we read "risky" (to be confirmed with Ignacia):
nobody declines a safe organ in equilibrium, so the literal reading would be FCFS itself, while the
paper's claims (the same waiting times for any epsilon, Prop. 11: the welfare of FCFS with
epsilon = infinity, the buffer queue of its footnote) need decliners of risky organs to be skipped.

The patients see whether they are still eligible for risky kidneys (view: eligible_risky), so a
rule can depend on it (the two-state Bellman best response does). Under Pi the offers a patient
gets depend on her own past declines: Bellman needs the two states (bellman.backward_two_states);
qlearning's targets and the bandit's replay assume the opposite and are biased here.

PiLiteral ("pi_literal"): the paper's wording taken literally, risky kidneys only to the patients who
have not declined a SAFE kidney yet. Kept to compare with our reading. A patient's offers then depend
on her own safe declines, which the two-state Bellman does not model (it loses eligibility by declining
a risky kidney): the Bellman numbers are flagged as not valid, the small-group test is the judge.
"""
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
