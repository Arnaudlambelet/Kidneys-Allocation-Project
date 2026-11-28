"""What every patient policy must provide. One policy per patient type."""


class Policy:
    def decide(self, obs, rng):
        """Bool array, True = accept, one entry per row of obs. Stores nothing."""
        raise NotImplementedError

    def update(self, outputs):
        """Learn from the outputs of a round (nothing for fixed rules)."""

    def set_mode(self, mode):
        """'train' may explore, 'eval' does not."""
        self.mode = mode

    def state(self):
        """Current parameters, to check convergence and to save."""
        return {}
