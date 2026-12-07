"""A small neural network for regression on [0, 1] (PyTorch), used by NeuralQLearning.

MLP: inputs standardized -> 32 ReLU -> 32 ReLU -> 1 sigmoid. Trained with Adam on mini-batches
(mean squared error). Warm start: fit() continues from the current weights, so calling it once
per round of learning moves the network gradually, like the table's `step` does.

Predictions run in numpy (a copy of the weights, refreshed after each fit): the engine asks
for a decision about every kidney, and a torch call per kidney would be slow.
"""
import numpy as np
import torch
from torch import nn


class MLP:
    def __init__(self, n_inputs, hidden=32, lr=1e-3, seed=0, init_output=0.5):
        """init_output: the constant the network predicts before any training (in (0, 1))."""
        torch.manual_seed(seed)                       # same weights for the same seed
        self.gen = torch.Generator().manual_seed(seed)  # mini-batch order
        self.net = nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        # start as a constant: last layer weights 0, bias = logit(init_output)
        with torch.no_grad():
            self.net[-1].weight.zero_()
            p = float(np.clip(init_output, 1e-3, 1 - 1e-3))
            self.net[-1].bias.fill_(np.log(p / (1 - p)))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.mean = np.zeros(n_inputs)                # input standardization, set at the first fit
        self.std = np.ones(n_inputs)
        self.scaled = False
        self._copy_weights()

    def _standardize(self, X):
        return (np.asarray(X, float) - self.mean) / self.std

    def _copy_weights(self):
        self.W = [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
                  for layer in self.net if isinstance(layer, nn.Linear)]

    def predict(self, X):
        """Predictions in [0, 1] for the rows of X (numpy forward pass)."""
        h = self._standardize(X)
        for k, (W, b) in enumerate(self.W):
            h = h @ W + b
            if k < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return 1.0 / (1.0 + np.exp(-h[:, 0]))

    def get_weights(self):
        return [p.detach().clone() for p in self.net.parameters()]

    def blend(self, old, step):
        """Move the weights only `step` of the way from `old` to their current value
        (damping between rounds, like the table's V <- (1 - step) V + step V_new)."""
        with torch.no_grad():
            for p, o in zip(self.net.parameters(), old):
                p.copy_((1 - step) * o + step * p)
        self._copy_weights()

    def fit(self, X, y, epochs=3, batch_size=1024):
        """A few epochs of Adam on (X, y), from the current weights. Returns the last epoch's MSE.
        The standardization is fixed at the first call: later calls keep the same input scale,
        so the weights keep their meaning from one round to the next."""
        X = np.asarray(X, float)
        if not self.scaled:
            self.mean = X.mean(axis=0)
            self.std = np.maximum(X.std(axis=0), 1e-6)   # a constant input (one nu per type) -> 0
            self.scaled = True
        Xt = torch.tensor(self._standardize(X), dtype=torch.float32)
        yt = torch.tensor(np.asarray(y, float), dtype=torch.float32)
        loss_fn = nn.MSELoss()
        n = len(yt)
        for _ in range(epochs):
            order = torch.randperm(n, generator=self.gen)
            total = 0.0
            for i in range(0, n, batch_size):
                idx = order[i:i + batch_size]
                pred = torch.sigmoid(self.net(Xt[idx])[:, 0])
                loss = loss_fn(pred, yt[idx])
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total += float(loss) * len(idx)
        self._copy_weights()
        return total / max(n, 1)
