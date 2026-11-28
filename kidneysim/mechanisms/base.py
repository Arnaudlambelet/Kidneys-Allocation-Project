"""What every mechanism must provide. Subclasses change only what they need."""


class Mechanism:
    batch_size = 1   # patients asked per round (k)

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
