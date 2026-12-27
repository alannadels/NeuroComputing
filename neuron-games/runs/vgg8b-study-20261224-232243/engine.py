"""Explicit block composition. No tracing or autograd."""
import math
import torch
from torch.nn import functional as F

from .controller import Controller


class Batch:
    def __init__(self, game, n):
        self.game, self.n = game, n
        self.saved = []

    def keep(self, x):
        # A slice on its own can pin the entire batch.
        return x[:self.n].clone(memory_format=torch.contiguous_format)


class NeuronGames:
    def __init__(self, model, blocks, seed=0, *, controller=None, feedback="kp", decay=.0001):
        if feedback not in ("kp", "symmetric", "direct"):
            raise ValueError(feedback)
        self.model, self.blocks = model, blocks
        self.controller = controller or Controller(seed)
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
        n = self.controller.rows(len(x))
        batch = Batch(self, n)
        logits = self.blocks.forward(x, batch)
        prob = logits[:n].softmax(1)
        target = F.one_hot(labels[:n], logits.size(1))
        batch.error = (prob - target) / n
        if hasattr(self, "prepare_credit"):
            self.prepare_credit(batch, target.to(prob))
        self.blocks.learn(batch.error, batch)
        if batch.saved:
            raise RuntimeError("unconsumed eligibility")
        self.controller.finish(n, len(x))
        return logits, n

    @torch.no_grad()
    def step(self, optimizer, x, labels):
        optimizer.zero_grad(set_to_none=True)
        result = self.gradients(x, labels)
        if self.mode == "kp":
            # Mirror the actual optimizer displacement, including momentum.
            for w in self.feedback:
                w.mul_(1 - self.decay)
            # Plain momentum SGD exposes the exact displacement without a model copy.
            fast = type(optimizer) is torch.optim.SGD and all(
                group["momentum"] > 0 and not group["nesterov"] and not group["differentiable"]
                for group in optimizer.param_groups)
            if fast:
                rates = {p: group["lr"] for group in optimizer.param_groups for p in group["params"]}
            else:
                before = [w.clone() for w in self.feedback]
        optimizer.step()
        if self.mode == "kp":
            if fast:
                for w, b in self.feedback.items():
                    b.mul_(1 - self.decay).add_(optimizer.state[w]["momentum_buffer"], alpha=-rates[w])
            else:
                for (w, b), old in zip(self.feedback.items(), before):
                    b.mul_(1 - self.decay).add_(w - old)
        return result





