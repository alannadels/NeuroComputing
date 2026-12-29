"""Synthetic operator checks. Requires PyTorch, no data or training."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ng_continuous.shared_credit import SharedCredit, apply_rows, inject, ordered_draw, projection
from ng_continuous.engine import NeuronGames
from ng_continuous.operators import Affine, Flatten, Gate, LIF, Mean, Normalize, Residual, Sequence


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


class AdditiveFixture(nn.Module):
    """Small shape-preserving branches exercise joins and both head forms."""
    def __init__(self, pool):
        super().__init__()
        self.first = nn.Conv2d(2, 4, 1)
        self.conv = nn.Conv2d(4, 4, 3, padding=1, groups=2)
        self.bn = nn.BatchNorm2d(4)
        self.skip = nn.Conv2d(4, 4, 1)
        self.pool = nn.AdaptiveAvgPool2d(1) if pool else None
        self.linear = nn.Linear(4, 3)

    def forward(self, x):
        x = self.first(x)
        x = self.bn(self.conv(x)) + self.skip(x)
        x = torch.relu(x) + x
        x = self.pool(x).flatten(1) if self.pool else x.mean((2, 3))
        return self.linear(x)


def check_discovery():
    for pool in (False, True):
        net = AdditiveFixture(pool)
        ref, native = deepcopy(net), deepcopy(net)
        trunk = Sequence(Affine(ref.first, first=True),
                         Residual(Sequence(Affine(ref.conv), Normalize(ref.bn)), Affine(ref.skip)),
                         Residual(Gate()))
        explicit = SharedCredit(ref, trunk, Sequence(Mean(), Affine(ref.linear)), seed=9)
        automatic = SharedCredit(net, seed=9)
        optimizers = [torch.optim.SGD(m.parameters(), lr=.03, momentum=.9) for m in (net, ref)]
        for n in (7, 3):
            x = torch.randn(n, 2, 6, 6, requires_grad=True)
            y = torch.arange(n) % 3
            native.load_state_dict(net.state_dict())
            with torch.no_grad():
                expected = native(x)
                delta = [b - w for w, b in automatic.feedback.items()]
            out, k = automatic.step(optimizers[0], x, y)
            other, count = explicit.step(optimizers[1], x, y)
            if out.requires_grad or k != count or x.grad is not None:
                raise AssertionError("Unexpected graph or sample count")
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(out, other)
            torch.testing.assert_close(net.bn.running_mean, native.bn.running_mean)
            torch.testing.assert_close(net.bn.running_var, native.bn.running_var)
            torch.testing.assert_close(net.bn.num_batches_tracked, native.bn.num_batches_tracked)
            torch.testing.assert_close(automatic.rng.get_state(), explicit.rng.get_state())
            for w, v in zip(net.parameters(), ref.parameters(), strict=True):
                torch.testing.assert_close(w.grad, v.grad)
                torch.testing.assert_close(w, v)
            for gap, (w, b) in zip(delta, automatic.feedback.items(), strict=True):
                torch.testing.assert_close(b - w, gap * (1 - automatic.decay))

    for bad in (nn.Sigmoid(), nn.Flatten(0)):
        try:
            SharedCredit(nn.Sequential(nn.Conv2d(2, 4, 1), bad, nn.Flatten(), nn.Linear(4, 3)))
        except ValueError:
            continue
        raise AssertionError("An unsupported operation was silently accepted")


def check_models():
    from ng_continuous.models import MobileNetV2, resnet18, vgg8b

    # Archived forward MACs per image guard against silent stride or stem changes.
    cases = ((vgg8b, 7, (949364736, 949456896)),
             (resnet18, 20, (555422720, 555468800)),
             (MobileNetV2, 52, (87976448, 88091648)))
    for build, pairs, costs in cases:
        for classes, macs in zip((10, 100), costs, strict=True):
            model = build(num_classes=classes).train()
            x = torch.randn(4, 3, 32, 32, requires_grad=True)
            labels = torch.arange(4) * (classes // 4)
            with torch.no_grad():
                native = deepcopy(model)
                products = []

                def count_macs(layer, inputs, output):
                    products.append(output.numel() * layer.weight[0].numel())

                for layer in native.modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        layer.register_forward_hook(count_macs)
                expected = native(x)
                if sum(products) != len(x) * macs:
                    raise AssertionError(f"Changed CIFAR architecture for {build.__name__}")
            game = SharedCredit(model, seed=301)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
            logits, count = game.step(optimizer, x, labels)
            if logits.shape != (len(x), classes) or logits.requires_grad or x.grad is not None:
                raise AssertionError(f"Invalid output or autograd state for {build.__name__}")
            if len(game.feedback) != pairs or not 0 <= count <= len(x):
                raise AssertionError(f"Missing KP weights or invalid draw for {build.__name__}")
            torch.testing.assert_close(logits, expected)
            for a, b in zip(model.buffers(), native.buffers(), strict=True):
                torch.testing.assert_close(a, b)
            for name, weight in model.named_parameters():
                if weight.grad is None or not torch.isfinite(weight.grad).all():
                    raise AssertionError(f"Missing or nonfinite drive for {build.__name__}.{name}")
            print(f"PASS {build.__name__}, {classes} classes, {pairs} KP pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="Also check all three CIFAR models (requires torchvision)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    check_draw()
    check_projection()
    check_composition()
    check_temporal_operators()
    check_discovery()
    print("PASS FX discovery, KP updates, cubic sampling, injection, projected weight and KP returns, forward and temporal drives.")
    if args.models:
        check_models()
