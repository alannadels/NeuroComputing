"""Reusable local learning operators. All saved examples use batch dimension zero."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Op:
    transport = probe = False
    direct = None

    def operators(self):
        yield self


class Sequence(Op):
    def __init__(self, *ops):
        self.ops = ops

    def operators(self):
        for op in self.ops:
            yield from op.operators()

    def forward(self, x, batch):
        for op in self.ops:
            x = op.forward(x, batch)
        return x

    def learn(self, signal, batch):
        for op in reversed(self.ops):
            signal = op.learn(signal, batch)
        return signal


class Residual(Sequence):
    def __init__(self, main, skip=None):
        super().__init__(main, skip or Sequence())

    def forward(self, x, batch):
        main, skip = self.ops
        return main.forward(x, batch) + skip.forward(x, batch)

    def learn(self, signal, batch):
        main, skip = self.ops
        side = skip.learn(signal, batch)
        return main.learn(signal, batch) + side


def dense_update(layer, drive, pre):
    layer.weight.grad = drive.reshape(-1, drive.size(-1)).T @ pre.reshape(-1, pre.size(-1))


class Affine(Op):
    def __init__(self, layer, first=False, direct=None):
        self.layer, self.transport, self.direct = layer, not first, direct
        self.probe = isinstance(layer, nn.Conv2d)

    def feedback_drive(self, signal, batch):
        return signal

    def forward(self, x, batch):
        batch.saved.append(batch.keep(x))
        return self.layer(x)

    def learn(self, signal, batch):
        x, layer = batch.saved.pop(), self.layer
        weight = batch.game.feedback.get(layer.weight)
        if self.probe:
            batch.game.controller.observe(self, signal)
            args = layer.stride, layer.padding, layer.dilation, layer.groups
            layer.weight.grad = nn.grad.conv2d_weight(x, layer.weight.shape, signal, *args)
            if layer.bias is not None:
                layer.bias.grad = signal.sum((0, 2, 3))
            if weight is not None:
                msg = self.feedback_drive(signal, batch)
                return nn.grad.conv2d_input(x[:len(msg)].shape, weight, msg, *args)
        else:
            dense_update(layer, signal, x)
            if layer.bias is not None:
                layer.bias.grad = signal.sum(0)
            if weight is not None:
                return self.feedback_drive(signal, batch) @ weight


class Normalize(Op):
    def __init__(self, layer):
        if not layer.affine or not layer.track_running_stats or layer.momentum is None:
            raise ValueError("expected affine BatchNorm with fixed momentum")
        self.layer = layer

    def forward(self, x, batch):
        bn = self.layer
        bn.num_batches_tracked.add_(1)
        out, mean, inv, _, _ = torch.ops.aten._batch_norm_impl_index(
            x, bn.weight, bn.bias, bn.running_mean, bn.running_var, True,
            bn.momentum, bn.eps, True)
        batch.saved.append((batch.keep(x), mean, inv))
        return out

    def learn(self, signal, batch):
        # Intentional legacy approximation: full forward stats, prefix reductions.
        x, mean, inv = batch.saved.pop()
        bn = self.layer
        drive, bn.weight.grad, bn.bias.grad = torch.ops.aten.native_batch_norm_backward(
            signal, x, bn.weight, bn.running_mean, bn.running_var, mean, inv,
            True, bn.eps, [True, True, True])
        return drive


class Gate(Op):
    def __init__(self, six=False):
        self.six = six

    def forward(self, x, batch):
        out = F.relu6(x) if self.six else F.relu(x)
        active = out[:batch.n] > 0
        if self.six:
            active.logical_and_(out[:batch.n] < 6)
        batch.saved.append(active)
        return out

    def learn(self, signal, batch):
        return signal * batch.saved.pop()


class MaxPool(Op):
    def __init__(self, layer):
        self.layer = layer

    def forward(self, x, batch):
        m = self.layer
        y, idx = F.max_pool2d(x, m.kernel_size, m.stride, m.padding,
                              m.dilation, m.ceil_mode, return_indices=True)
        batch.saved.append((x.shape[2:], batch.keep(idx)))
        return y

    def learn(self, signal, batch):
        (h, w), idx = batch.saved.pop()
        out = signal.new_zeros(batch.n, signal.size(1), h*w)
        out.scatter_add_(2, idx.flatten(2), signal.flatten(2))
        return out.reshape(batch.n, -1, h, w)


class Flatten(Op):
    def forward(self, x, batch):
        batch.saved.append(x.shape[1:])
        return x.flatten(1)

    def learn(self, signal, batch):
        return signal.reshape(batch.n, *batch.saved.pop())


class Mean(Op):
    def __init__(self, temporal=False, sqrt=False):
        self.temporal, self.sqrt = temporal, sqrt

    def forward(self, x, batch):
        dims = (1,) if self.temporal else (2, 3)
        count = math.prod(x.shape[i] for i in dims)
        scale = math.sqrt(count) if self.sqrt else count
        batch.saved.append((x.shape[1:], scale))
        return x.sum(dims) / scale

    def learn(self, signal, batch):
        shape, scale = batch.saved.pop()
        if signal is None:
            return None
        view = signal[:, None] if self.temporal else signal[:, :, None, None]
        return view.expand(batch.n, *shape) / scale


class LIF(Op):
    """Filtered local eligibility, no recurrent credit transport through time."""
    probe = True

    def __init__(self, layer, decay, threshold, *, recurrent=None, first=False,
                 direct=None, width=.6):
        self.layer, self.decay, self.threshold = layer, decay, threshold
        self.recurrent, self.width = recurrent, width
        self.transport, self.direct = not first, direct

    def forward(self, x, batch):
        currents = self.layer(x)
        v = spike = torch.zeros_like(currents[:, 0])
        spikes, slopes, traces, rec_traces = [], [], [], []
        pre = rec = 0.
        n = batch.n
        for inp, current in zip(x.unbind(1), currents.unbind(1)):
            pre = self.decay * pre + inp[:n]
            traces.append(pre)
            if self.recurrent is not None:
                rec = self.decay * rec + spike[:n]
                rec_traces.append(rec)
                v = self.decay*v + current + self.recurrent(spike) - self.threshold*spike
            else:
                v = self.decay*v + current
            z = v - self.threshold
            spike = (z >= 0).to(z)
            spikes.append(spike)
            if self.recurrent is not None:
                slopes.append((1 + z[:n].abs()).reciprocal().square())
            else:
                slopes.append((self.width - z[:n].abs()).relu() / self.width**2)
                v = v * (1 - spike)
        batch.saved.append((torch.stack(traces, 1), torch.stack(slopes, 1),
                            torch.stack(rec_traces, 1) if rec_traces else None))
        return torch.stack(spikes, 1)

    def learn(self, signal, batch):
        pre, slope, rec = batch.saved.pop()
        steps = pre.size(1)
        if batch.game.mode == "direct":
            scale = math.sqrt(steps) if self.recurrent is not None else steps
            signal = (batch.error @ self.direct)[:, None] / scale
        drive = signal * slope
        batch.game.controller.observe(self, drive)
        dense_update(self.layer, drive, pre)
        if self.layer.bias is not None:
            t = torch.arange(1, steps + 1, device=pre.device, dtype=pre.dtype)
            bias = (1 - self.decay**t) / (1 - self.decay)
            self.layer.bias.grad = bias @ drive.sum(0)
        if rec is not None:
            dense_update(self.recurrent, drive, rec)
        if self.transport and batch.game.mode != "direct":
            return drive @ batch.game.feedback[self.layer.weight]




