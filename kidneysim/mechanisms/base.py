"""What every mechanism must provide. Subclasses change only what they need."""


class Mechanism:
    batch_size = 1          # patients asked per round (k)
    needs_offers = False    # True if update() reads the offers log (train() then records it)
    wants_policies = False  # True if the mechanism reads the patients' rules (the oracle only):
                            # the engine then gives it the policies of each simulation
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

    def update(self, batch):
        """Learn between rounds from batch = list of (instance, raw outputs). Nothing by default."""

    def set_mode(self, mode):
        """'train' may explore, 'eval' does not."""
        self.mode = mode
