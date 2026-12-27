"""A shared bandit selects how many shuffled images teach all six filter banks."""
import numpy as np
import torch


class SharedBudget:
    sizes = (64, 96, 128)

    def __init__(self, seed):
        self.rng = np.random.default_rng(809 + seed)
        self.values = np.tile([-.04, -.02, .025], (6, 1))
        self.price = .012
        self.cost = np.array([.5, .75, 1.])
        self.trend = np.zeros(6)
        self.probes = [None] * 6
        self.steps = 0

    def choose(self):
        """Credit the last nine batches using the drop in local log signal power."""
        if self.steps % 9 == 0:
            if self.steps:
                power = torch.stack(self.probes).cpu().numpy() / 3
                if self.steps >= 18:
                    gain = np.clip(self.previous - power, -.3, .3)
                    reward = gain - self.trend
                    self.trend += .08 * reward
                    value = self.values[:, self.action]
                    value += .045 * (reward - value)
                    demand = self.cost[np.full(6, self.action)].mean()
                    self.price = .95 * self.price + .05 * (.002 + .024 * demand ** 2)
                self.previous = power
            utility = self.values - self.price * self.cost
            utility += np.array([-.003, 0., 0.])
            self.action = int((utility.mean(0) + .009 * self.rng.gumbel(size=3)).argmax())
        return self.sizes[self.action]

    def observe(self, layer, signal):
        if self.steps % 3 == 2:
            sample = signal[::4, ::4, ::2, ::2] * len(signal)
            power = sample.square().mean().clamp_min(1e-24).log()
            self.probes[layer] = power if self.steps % 9 == 2 else self.probes[layer] + power
