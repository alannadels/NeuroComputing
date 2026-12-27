"""Paired VGG8B participation controls, independent of the dataset loader."""
import torch
from torch.nn import functional as F
from . import NeuronGames, vgg
from .ablations import BoundedBeta


class CappedBeta(BoundedBeta):
    """Use the same latent Beta draws on [0.5,0.75]. Initial midpoint is 0.625."""
    def __init__(self, seed):
        super().__init__(seed)
        self.ratio = .625

    def _choose(self):
        super()._choose()
        self.ratio = .25 + .5*self.ratio

    def metrics(self):
        return dict(policy_mean=.5+.25*self.mean)


class Replay:
    def __init__(self, sizes):
        self.sizes = sizes
        self.index = 0

    def rows(self, batch):
        n = self.sizes[self.index]
        if not 1 <= n <= batch:
            raise ValueError("infeasible schedule")
        return n

    def observe(self, site, drive):
        pass

    def finish(self, rows, batch):
        assert self.rows(batch) == rows
        self.index += 1


def dense_mmac(mode, f, first, ratio):
    full = 3*f-first
    if mode == "small":
        return ratio*full/1e6
    if mode == "masked":
        return full/1e6
    return (f+(2*f-first)*ratio)/1e6


class Control:
    """Mirror the NG decay exactly. Only the KP case maintains extra feedback."""
    def __init__(self, net, schedule, mode, decay=.0001, seed=0):
        if mode not in ("small","symmetric","masked","kp"):
            raise ValueError(mode)
        self.net, self.mode, self.decay = net, mode, decay
        self.ctrl = schedule
        self.weights = [m.weight for m in net if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))][1:]
        if mode in ("symmetric","kp"):
            self.rule = NeuronGames(net,vgg(net),seed=seed,
                                    controller=schedule, feedback=mode, decay=decay)

    def step(self, opt, x, y):
        if self.mode == "kp":
            return self.rule.step(opt,x,y)
        opt.zero_grad(set_to_none=True)
        if self.mode == "symmetric":
            out, n = self.rule.gradients(x,y)
        else:
            n = self.ctrl.rows(len(x))
            if self.mode == "small" and n < 2:
                raise ValueError("training BatchNorm1d requires at least two examples")
            out = self.net(x[:n] if self.mode == "small" else x)
            F.cross_entropy(out[:n], y[:n]).backward()
            self.ctrl.finish(n,len(x))
        with torch.no_grad():
            torch._foreach_mul_(self.weights,1-self.decay)
        opt.step()
        return out.detach(),n


class Pair:
    def __init__(self, mode, source=None, policy=CappedBeta):
        self.mode, self.source, self.policy = mode, source, policy

    def build(self, net, seed):
        self.ctrl = self.policy(seed) if self.mode == "kp" else Replay(self.source)
        return Control(net,self.ctrl,self.mode,seed=seed)

    def metrics(self):
        if self.mode != "kp":
            return dict(replayed_steps=self.ctrl.index)
        return dict(price=self.ctrl.price, updates=self.ctrl.updates, **self.ctrl.metrics())

