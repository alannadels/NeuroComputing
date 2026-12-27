"""Shared bounded policies for the continuous participation ablation."""
import numpy as np
from .controller import Controller


class BoundedBeta(Controller):
    def __init__(self, seed):
        # The latent mean of 0.5 maps to the same initial 75% participation.
        super().__init__(seed, initial=.5)
        self.ratio = .75

    def _choose(self):
        super()._choose()
        self.ratio = .5 + .5*self.ratio

    def metrics(self):
        return dict(policy_mean=.5+.5*self.mean)


class Quadratic(Controller):
    """Fit Q_i(z) with z=4*(rho-.75). The feasible interval maps to [-1,1]."""
    exploration = .1

    def __init__(self, seed):
        super().__init__(seed)
        self.weights = None
        self.greedy = .75

    def _credit(self, reward, demand):
        z = 4*(demand-.75)
        features = np.array([1., z, z*z])
        residual = reward - self.weights @ features
        self.weights += self.rate*np.outer(residual, features)/(features @ features)

    def optimum(self):
        _, slope, curvature = self.weights.mean(0)
        slope -= self.price/4
        if curvature < 0:
            z = np.clip(-slope/(2*curvature), -1., 1.)
        else:
            z = 1. if slope > 0 else -1.
        return float(.75+.25*z)

    def _choose(self):
        if self.weights is None:
            # Zero prior benefit. Start the first measured window at the midpoint.
            self.weights = np.zeros((len(self.previous),3))
            return
        self.greedy = self.optimum()
        self.ratio = (self.rng.uniform(.5,1.) if self.rng.random() < self.exploration
                      else self.greedy)

    def metrics(self):
        return dict(greedy=self.greedy, coefficients=self.weights.tolist(),
                    policy_mean=(1-self.exploration)*self.greedy+self.exploration*.75)

