"""What every mechanism must provide. Subclasses change only what they need."""


class Mechanism:
    batch_size = 1          # patients asked per round (k)
    needs_offers = False    # True if update() reads the offers log (train() then records it)
    # for the Bellman checks (diagnostics.certify): does the order ignore the patient type (so the
    # offers of all types can be pooled)? does it depend on the patients' own (predicted) decisions
    # (then Bellman's best response is not valid, only the small-group simulation is)? does it skip
    # patients who declined a risky kidney (Pi: Bellman with two states)?
    type_blind = True
    offers_depend_on_decisions = False
    excludes_risky_decliners = False
    mode = "eval"

    def __init__(self, params):
        self.params = params

    def order(self, kidney, waiting, instance, time):
        """Eligible waiting patients, in the order they are offered the kidney."""
        raise NotImplementedError

    def view(self, patients):
        """Extra information shown to these patients (empty by default)."""
        return {}

    def on_decline(self, patients, kidney, time):
        """Consequences of declining (none by default)."""

    def start_world(self, params, policies):
        """Called by the engine at the start of every simulation, with that world's parameters
        and policies (a small test group adds a type and a rule). Nothing by default; the oracle
        keeps the policies, the predictor the patient types."""

    def update(self, batch):
        """Learn between rounds from batch = list of (instance, raw outputs). Nothing by default."""

    def set_mode(self, mode):
        """'train' may explore, 'eval' does not."""
        self.mode = mode
