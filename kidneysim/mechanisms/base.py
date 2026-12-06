"""What every mechanism must provide. Subclasses change only what they need."""


class Mechanism:
    batch_size = 1        # patients asked per round (k)
    needs_offers = False  # True if update() reads the offers table
    type_blind = False    # True if the order never looks at the patient type

    def __init__(self, params):
        self.params = params
        self.mode = "train"

    # Optional learning between rounds (added for the screening mechanisms, like Policy):
    def update(self, batch):
        """Learn from a round: batch = list of (instance, raw outputs). Nothing by default."""

    def set_mode(self, mode):
        """'train' may explore, 'eval' does not."""
        self.mode = mode

    def state(self):
        return {}

    def order(self, kidney, waiting, instance, time):
        """Eligible waiting patients, in the order they are offered the kidney."""
        raise NotImplementedError

    def view(self, patients):
        """Extra information shown to these patients (empty by default)."""
        return {}

    def on_decline(self, patients, kidney, time):
        """Consequences of declining (none by default)."""
