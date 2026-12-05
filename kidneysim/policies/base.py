"""What every patient policy must provide. One policy per patient type."""


class Policy:
    needs_offers = False   # True if update() reads the offers log (train() then records it)

    def decide(self, obs, rng):
        """Bool array, True = accept, one entry per row of obs. Stores nothing."""
        raise NotImplementedError

    def update(self, batch):
        """Learn from a round: batch = list of (instance, raw outputs). Nothing for fixed rules."""

    def changed(self, old_state):
        """Did the decision rule change since `old_state` (a previous state())? Used to stop training."""
        return False

    def set_mode(self, mode):
        """'train' may explore, 'eval' does not."""
        self.mode = mode

    def state(self):
        """Current parameters, to check convergence and to save."""
        return {}
