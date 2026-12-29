"""Local KP updates without an autograd graph."""
import math
import torch
from torch.nn import functional as F


class Batch:
    def __init__(self, game, n):
        self.game, self.n = game, n
        self.saved = []

    def keep(self, x):
        # Both learning paths preserve the full batch through every operator.
        return x


class NeuronGames:
    def __init__(self, model, blocks, seed=0, *, feedback="kp", decay=.0001):
        if feedback not in ("kp", "symmetric", "direct"):
            raise ValueError(feedback)
        self.model, self.blocks = model, blocks
        self.mode, self.decay = feedback, decay
        self.feedback = {}
        gen = torch.Generator().manual_seed(7919 + seed)
        self.sites = []
        for op in blocks.operators():
            if op.probe:
                self.sites.append(op)
            if op.transport:
                w = op.layer.weight
                if feedback == "kp":
                    sample = torch.rand(w.shape, generator=gen)*2-1
                    self.feedback[w] = (sample / math.sqrt(w[0].numel())).to(w)
                elif feedback == "symmetric":
                    self.feedback[w] = w
                elif op.direct is None:
                    raise ValueError("direct mode requires direct LIF projections")
        if not self.sites:
            raise ValueError("no learning populations")

    @torch.no_grad()
    def gradients(self, x, labels):
        if not self.model.training or not len(x) or len(x) != len(labels):
            raise ValueError("expected a nonempty training batch")
        n = len(x)
        batch = Batch(self, n)
        logits = self.blocks.forward(x, batch)
        prob = logits.softmax(1)
        target = F.one_hot(labels, logits.size(1))
        batch.error = (prob - target) / n
        self.blocks.learn(batch.error, batch)
        if batch.saved:
            raise RuntimeError("unconsumed eligibility")
        return logits, n

    @torch.no_grad()
    def step(self, optimizer, x, labels):
        optimizer.zero_grad(set_to_none=True)
        result = self.gradients(x, labels)
        self.advance(optimizer)
        return result

    @torch.no_grad()
    def advance(self, optimizer):
        """Apply an already computed drive once, mirroring the displacement."""
        if self.mode != "kp" or not self.feedback:
            optimizer.step()
            return
        weights, feedback = list(self.feedback), list(self.feedback.values())
        groups = optimizer.param_groups
        fast = (type(optimizer) is torch.optim.SGD and len(groups) == 1
                and groups[0]["momentum"] > 0 and not groups[0]["nesterov"]
                and not groups[0]["differentiable"])
        if fast:
            torch._foreach_mul_(feedback, 1 - self.decay)
            torch._foreach_mul_(weights, 1 - self.decay)
            optimizer.step()
            buffers = [optimizer.state[w]["momentum_buffer"] for w in weights]
            torch._foreach_add_(feedback, buffers, alpha=-groups[0]["lr"])
        else:
            for w in weights:
                w.mul_(1 - self.decay)
            before = [w.clone() for w in weights]
            optimizer.step()
            for w, b, old in zip(weights, feedback, before):
                b.mul_(1 - self.decay).add_(w - old)
