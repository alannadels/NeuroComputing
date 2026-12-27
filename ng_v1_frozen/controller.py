"""One participation decision per window, made before the next forward."""
import math
import numpy as np
import torch


class Controller:
    def __init__(self, seed, *, initial=.75, concentration=12., rate=.045,
                 cap=1., fixed=None):
        if not (0 < initial < 1 and concentration > 0 and rate > 0 and 0 < cap <= 1):
            raise ValueError("invalid controller parameters")
        if fixed is not None and not 0 < fixed <= cap:
            raise ValueError("fixed ratio must be in (0, cap]")
        self.rng = np.random.default_rng(809 + seed)
        self.theta = math.log(initial / (1 - initial))
        self.cap, self.fixed = cap, fixed
        self.concentration, self.rate = concentration, rate
        self.price, self.baseline = .012, 0.
        self.steps = self.updates = 0
        self.previous = None
        self.probes = {}
        self.cost = 0.
        self.ratio = fixed if fixed is not None else cap * initial

    @property
    def mean(self):
        return 1 / (1 + math.exp(-self.theta))

    def rows(self, batch):
        if batch < 1:
            raise ValueError("empty batch")
        return min(batch, max(1, math.ceil(self.ratio * batch)))

    def observe(self, site, drive):
        if self.fixed is not None or self.steps % 3 != 2:
            return
        # B,C,H,W or B,T,C. Undo mean-loss scaling before measuring.
        sample = (drive[::4, ::4, ::2, ::2] if drive.ndim == 4
                  else drive[::4, ::2, ::4])
        power = (sample * len(drive)).square().mean().clamp_min(1e-24).log()
        self.probes[site] = self.probes.get(site, 0.) + power

    def finish(self, rows, batch):
        self.steps += 1
        if self.fixed is not None:
            return
        self.cost += rows / batch
        if self.steps % 9:
            return
        if not self.probes:
            raise RuntimeError("no population supplied a learning signal")
        power = torch.stack(list(self.probes.values())).cpu().numpy() / 3
        if not np.isfinite(power).all():
            raise FloatingPointError("invalid signal power")
        self.probes.clear()
        demand = self.cost / 9
        self.cost = 0.
        if self.previous is None:
            self.trend = np.zeros_like(power)
        else:
            reward = np.clip(self.previous - power, -.3, .3) - self.trend
            self.trend += .08 * reward
            self._credit(reward, demand)
            self.price = .95 * self.price + .05 * (.002 + .024 * demand**2)
            self.updates += 1
        self.previous = power
        self._choose()

    def _credit(self, reward, demand):
        utility = float(reward.mean()) - self.price * demand
        # Score of the draw that produced this window, before updating baseline.
        self.theta = float(np.clip(self.theta + self.rate * self.score *
                                   (utility - self.baseline), -5., 5.))
        self.baseline += .08 * (utility - self.baseline)

    def _choose(self):
        mu = self.mean
        a, b = self.concentration * mu, self.concentration * (1 - mu)
        draw = self.rng.beta(a, b)
        psi_a, psi_b = torch.special.digamma(torch.tensor([a, b], dtype=torch.double)).tolist()
        self.score = self.concentration * mu * (1 - mu) * (
            math.log(max(draw, 1e-300)) - math.log(max(1 - draw, 1e-300)) - psi_a + psi_b)
        self.ratio = self.cap * draw


