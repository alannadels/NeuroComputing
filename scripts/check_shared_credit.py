"""Synthetic operator checks. Requires PyTorch, no data or training."""
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ng_continuous.shared_credit import SharedCredit, apply_rows, inject, ordered_draw, projection
from ng_continuous.engine import NeuronGames
from ng_continuous.operators import Affine, Flatten, Gate, LIF, Mean, Normalize, Sequence


def check_draw():
    for scores in (torch.zeros(7), torch.ones(7), torch.tensor([0., 1., 9., 3., 9., 2., 1.])):
        mean = scores.double().pow(3).mean().pow(1 / 3)
        expected = (scores / mean).clamp_max(1) if mean else torch.zeros_like(scores)
        for shift in (.012, .38, .93):
            ids, p = ordered_draw(scores, shift)
            torch.testing.assert_close(p, expected)
            # Explicit shifted unit lattice, independent of the vectorized implementation.
            start = 0.
            selected = []
            for j in scores.argsort(stable=True).tolist():
                stop = start + float(p[j])
                if any(start <= i + shift < stop for i in range(len(p))):
                    selected.append(j)
                start = stop
            torch.testing.assert_close(ids, torch.tensor(sorted(selected), dtype=torch.long))
            message = torch.randn(len(p), 3, 2, 2)
            correct = torch.zeros_like(message)
            correct[ids] = message[ids] / p[ids, None, None, None]
            torch.testing.assert_close(inject(message, ids, p), correct)


def check_projection():
    for n in (1, 5, 11):
        x = torch.randn(n, 4, 7, 5, dtype=torch.double)
        d = torch.randn(n, 6, 7, 5, dtype=torch.double)
        w = torch.randn(6, 2, 3, 3, dtype=torch.double)
        for k in sorted({0, 1, n-1, n}):
            ids = torch.randperm(n)[:k]
            other = torch.ones(n, dtype=torch.bool)
            other[ids] = False
            a = projection(ids, n, x)
            mean_drive = d.clone()
            if k < n:
                mean_drive[other] = d[other].mean(0)
            xx, dd = apply_rows(a, x), apply_rows(a, d)
            torch.testing.assert_close(apply_rows(a.T, dd), mean_drive)
            kw = dict(padding=1, groups=2)
            torch.testing.assert_close(nn.grad.conv2d_weight(xx, w.shape, dd, **kw),
                                       nn.grad.conv2d_weight(x, w.shape, mean_drive, **kw))
            z = nn.grad.conv2d_input(xx.shape, w, dd, **kw)
            torch.testing.assert_close(apply_rows(a.T, z),
                                       nn.grad.conv2d_input(x.shape, w, mean_drive, **kw))


@torch.no_grad()
def check_composition():
    # A small operator fixture, independent of the research model adapters.
    net = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
                        nn.Conv2d(4, 4, 1, groups=2), nn.Flatten(), nn.Linear(4*5*5, 3))
    x = torch.randn(7, 2, 5, 5)
    y = torch.arange(len(x)) % 3
    expected = deepcopy(net)(x)
    trunk = Sequence(Affine(net[0], first=True), Normalize(net[1]), Gate(), Affine(net[3]))
    head = Sequence(Flatten(), Affine(net[5]))
    game = SharedCredit(net, trunk, head, seed=0)
    actual, k = game.gradients(x, y)
    torch.testing.assert_close(actual, expected)
    if not 0 <= k <= len(x) or not game.feedback:
        raise AssertionError("Missing feedback or invalid sample")
    for name, w in net.named_parameters():
        if w.grad is None or w.grad.shape != w.shape or not torch.isfinite(w.grad).all():
            raise AssertionError(name)


@torch.no_grad()
def check_temporal_operators():
    # Dense KP on synthetic sequence data. No temporal H3 claim.
    net = nn.ModuleList([nn.Linear(3, 4, bias=False), nn.Linear(4, 2)])
    blocks = Sequence(LIF(net[0], decay=.9, threshold=.5, first=True),
                      Mean(temporal=True), Affine(net[1]))
    game = NeuronGames(net, blocks, seed=0)
    x = torch.randn(5, 6, 3)
    logits, n = game.gradients(x, torch.arange(len(x)) % 2)
    if n != len(x) or logits.shape != (5, 2) or not game.feedback:
        raise AssertionError("Invalid temporal KP pass")
    for w in net.parameters():
        if w.grad is None or not torch.isfinite(w.grad).all():
            raise AssertionError("Invalid LIF drive")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)
    check_draw()
    check_projection()
    check_composition()
    check_temporal_operators()
    print("PASS cubic sampling, injection, projected weight and KP returns, forward and temporal drives.")
