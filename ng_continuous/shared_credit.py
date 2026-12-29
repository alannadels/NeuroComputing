"""Shared-credit H3 over a pair of universal operator sequences.

The caller supplies the trunk, dense head and training seed. The first axis
indexes examples. The adapter owns topology, including the trunk/head cut.
"""
from copy import deepcopy
from functools import partial

import torch
from torch import nn

from ng_v1_frozen.engine import NeuronGames
from ng_v1_frozen.operators import Affine, Sequence
from .h2 import proposal_size
from .h2_shared import WholeBatch


def ordered_draw(scores, offset):
    """Cubic admission and one uniform shift of the score-ordered lattice."""
    high = scores.amax()
    relative = scores / torch.where(high > 0, high, torch.ones_like(high))
    scale = relative.pow(3).mean().pow(1. / 3)
    p = (relative / torch.where(scale > 0, scale, torch.ones_like(scale))).clamp_max_(1)
    order = scores.double().argsort(stable=True)
    cumulative = p.double().index_select(0, order).cumsum(0)
    end = (cumulative - offset).ceil()
    hits = end > torch.cat((end.new_zeros(1), end[:-1]))
    keep = torch.empty_like(hits).scatter_(0, order, hits)
    return keep.nonzero().flatten(), p


def inject(message, ids, p):
    """Apply inverse inclusion weights once and preserve the full batch axis."""
    inverse = p.index_select(0, ids).double().reciprocal().to(message.dtype)
    shape = (-1,) + (1,) * (message.ndim - 1)
    selected = message.index_select(0, ids) * inverse.view(shape)
    return torch.zeros_like(message).index_copy_(0, ids, selected)


def projection(ids, n, like):
    """Selected basis rows plus the normalized complement when nonempty."""
    k = len(ids)
    a = like.new_zeros((k + int(k < n), n))
    a[:k].scatter_(1, ids[:, None], 1.)
    if k < n:
        a[-1].fill_((n - k) ** (-.5))
        a[-1].index_fill_(0, ids, 0.)
    return a


def apply_rows(a, x):
    return (a @ x.flatten(1)).view(-1, *x.shape[1:])


def _learn_conv(op, drive, batch):
    x = batch.saved.pop()
    layer, a = op.layer, batch.projection
    args = layer.stride, layer.padding, layer.dilation, layer.groups
    xx, dd = apply_rows(a, x), apply_rows(a, drive)
    w = layer.weight
    w.grad = nn.grad.conv2d_weight(xx, w.shape, dd, *args)
    if layer.bias is not None:
        # The projection preserves the sum of the incoming rows.
        layer.bias.grad = drive.sum((0, 2, 3))
    feedback = batch.game.feedback.get(w)
    if feedback is not None:
        z = nn.grad.conv2d_input(xx.shape, feedback, op.feedback_drive(dd, batch), *args)
        return apply_rows(a.T, z)


class SharedCredit(NeuronGames):
    """Use gradients() for inspection or inherited step() for a KP update."""

    def __init__(self, model, trunk, head, *, seed):
        # Give this instance private operators without copying the model weights.
        layers = {id(m): m for m in model.modules()}
        blocks = deepcopy(Sequence(trunk, head), layers)
        super().__init__(model, blocks, seed, controller=self, feedback="kp")
        self.trunk, self.head = blocks.ops
        for op in self.trunk.operators():
            if isinstance(op, Affine) and isinstance(op.layer, nn.Conv2d):
                op.learn = partial(_learn_conv, op)
        device = next(model.parameters()).device
        self.rng = torch.Generator(device=device).manual_seed(seed + 32719)

    def observe(self, site, signal):
        # The frozen operator interface calls this hook. No allocation policy.
        pass

    @torch.no_grad()
    def gradients(self, x, labels):
        n = len(labels)
        if not self.model.training or not n or n != len(x):
            raise ValueError("Expected a nonempty training batch with matching labels")
        batch = WholeBatch(self, n)
        features = self.trunk.forward(x, batch)
        logits = self.head.forward(features, batch)
        target = torch.zeros_like(logits).scatter_(1, labels[:, None], 1.)
        batch.error = (logits.softmax(1) - target) / n
        message = self.head.learn(batch.error, batch)
        scores = proposal_size(features, message, False)
        shift = torch.rand(1, generator=self.rng, device=x.device, dtype=torch.float64)
        ids, p = ordered_draw(scores, shift)
        batch.projection = projection(ids, n, message)
        credit = inject(message, ids, p)
        del features, message
        self.trunk.learn(credit, batch)
        if batch.saved:
            raise RuntimeError("Unconsumed operator state")
        return logits, len(ids)
