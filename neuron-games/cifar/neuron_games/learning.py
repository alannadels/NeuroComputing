"""VGG8B local learning. No autograd graph, auxiliary heads or probe runs."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .budget import SharedBudget

_BN = (nn.BatchNorm1d, nn.BatchNorm2d)
_WEIGHTED = (nn.Conv2d, nn.Linear)


class NeuronGames:
    """Train an ordinary VGG8B sequential model with SGD and KP feedback."""

    def __init__(self, model, seed, decay=.0001):
        self.model = model
        self.mods = list(model)
        self.decay = decay
        self.budget = SharedBudget(seed)
        self.conv = [i for i, m in enumerate(model) if isinstance(m, nn.Conv2d)]
        if len(self.conv) != 6:
            raise ValueError("Expected the six VGG8B convolutions")
        self._bn_idx = [i for i, m in enumerate(model) if isinstance(m, _BN)]
        self._bns = [model[i] for i in self._bn_idx]
        self._rs = None
        self.feedback = {}
        gen = torch.Generator().manual_seed(seed + 7919)
        for i, m in enumerate(model):
            if isinstance(m, _WEIGHTED) and i != self.conv[0]:
                w = m.weight
                bound = 1.0 / math.sqrt(w[0].numel())
                self.feedback[i] = ((torch.rand(w.shape, generator=gen) * 2 - 1) * bound).to(w)

    @torch.no_grad()
    def _snap_running_stats(self):
        cur = [t for m in self._bns for t in (m.running_mean, m.running_var)]
        if self._rs is None or len(self._rs) != len(cur):
            self._rs = [torch.empty_like(t) for t in cur]
        torch._foreach_copy_(self._rs, cur)

    @torch.no_grad()
    def _finish_bn_stats(self, saved: list) -> None:
        """Batch mean and 1/std of every BatchNorm of this forward, all at once.
        With running statistics and momentum c the kernel did
        r_new = (1 - c) r_old + c * batch_stat (variance unbiased), so
        batch_stat = r_old + (r_new - r_old) / c: a few batched ops on per-channel
        vectors instead of a second pass over the activations."""
        todo = [i for i in self._bn_idx if saved[i] is not None and saved[i][1] is None]
        if not todo:
            return
        ms = [self.mods[i] for i in todo]
        ks = [self._bns.index(m) for m in ms]
        cs = [float(m.momentum) for m in ms]
        mean = torch._foreach_sub([m.running_mean for m in ms], [self._rs[2 * k] for k in ks])
        torch._foreach_div_(mean, cs)
        torch._foreach_add_(mean, [self._rs[2 * k] for k in ks])
        var = torch._foreach_sub([m.running_var for m in ms], [self._rs[2 * k + 1] for k in ks])
        torch._foreach_div_(var, cs)
        torch._foreach_add_(var, [self._rs[2 * k + 1] for k in ks])
        ns = [saved[i][0].numel() // saved[i][0].shape[1] for i in todo]
        torch._foreach_mul_(var, [(n - 1) / n for n in ns])
        torch._foreach_add_(var, [float(m.eps) for m in ms])
        torch._foreach_rsqrt_(var)
        for i, mu, istd in zip(todo, mean, var):
            saved[i] = (saved[i][0], mu, istd)

    def _forward(self, x):
        self._snap_running_stats()
        saved = []
        for m in self.mods:
            if isinstance(m, nn.MaxPool2d):
                size = x.shape[-2:]
                x, idx = F.max_pool2d(x, m.kernel_size, m.stride, return_indices=True)
                saved.append((idx, size))
            elif isinstance(m, nn.ReLU):
                x = m(x)
                saved.append(x)
            else:
                if isinstance(m, _BN):
                    saved.append((x, None, None))
                elif isinstance(m, nn.Flatten):
                    saved.append(x.shape)
                else:
                    saved.append(x)
                x = m(x)
        self._finish_bn_stats(saved)
        return x, saved

    def _local_updates(self, saved, signal, n):
        # The forward statistics cover all 128 examples. Only the selected
        # prefix participates in the local BatchNorm backward reductions.
        for i in reversed(range(len(self.mods))):
            m, value = self.mods[i], saved[i]
            saved[i] = None
            if isinstance(m, nn.ReLU):
                signal = torch.ops.aten.threshold_backward(signal, value[:n], 0)
            elif isinstance(m, _BN):
                x, mean, invstd = value
                signal, m.weight.grad, m.bias.grad = torch.ops.aten.native_batch_norm_backward(
                    signal, x[:n], m.weight, m.running_mean, m.running_var,
                    mean, invstd, True, m.eps, [True, True, True])
            elif isinstance(m, nn.Linear):
                m.weight.grad = signal.T @ value[:n]
                if m.bias is not None:
                    m.bias.grad = signal.sum(0)
                signal = signal @ self.feedback[i]
            elif isinstance(m, nn.Flatten):
                signal = signal.reshape(n, *value[1:])
            elif isinstance(m, nn.MaxPool2d):
                idx, (h, w) = value
                routed = signal.new_zeros(n, signal.size(1), h * w)
                routed.scatter_add_(2, idx[:n].flatten(2), signal.flatten(2))
                signal = routed.view(n, -1, h, w)
            elif isinstance(m, nn.Conv2d):
                self.budget.observe(self.conv.index(i), signal)
                m.weight.grad = torch.nn.grad.conv2d_weight(
                    value[:n], m.weight.shape, signal, padding=m.padding)
                if m.bias is not None:
                    m.bias.grad = signal.sum((0, 2, 3))
                if i in self.feedback:
                    signal = F.conv_transpose2d(signal, self.feedback[i], padding=m.padding)

    @torch.no_grad()
    def step(self, optimizer, images, targets):
        """Return the full-batch logits and the number of examples used for updates."""
        if len(images) != 128 or len(targets) != 128:
            raise ValueError("The learned budget requires batches of 128")
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, saved = self._forward(images)
        n = self.budget.choose()
        labels = F.one_hot(targets[:n], logits.size(1)).to(logits)
        self._local_updates(saved, (logits[:n].log_softmax(1).exp() - labels) / n, n)
        self.budget.steps += 1

        # KP tracks the optimizer delta before applying the same decay to W and B.
        weights = [self.mods[i].weight for i in self.feedback]
        feedback = list(self.feedback.values())
        if not hasattr(self, "_before"):
            self._before = [torch.empty_like(w) for w in weights]
        torch._foreach_copy_(self._before, weights)
        optimizer.step()
        delta = torch._foreach_sub(weights, self._before)
        torch._foreach_add_(weights, self._before, alpha=-self.decay)
        torch._foreach_mul_(feedback, 1 - self.decay)
        torch._foreach_add_(feedback, delta)
        return logits, n
