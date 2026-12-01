"""Budget convolution update work using Neuron Games eligibility credit."""
from collections import deque
import random

import torch
from torch.nn import functional as F

from ..modulator.eligibility_shapley import shapley_values
from .local_rule import conv_weight_update


def sampled_weight_update(x, signal, conv, phase, grid=(2, 2)):
    """Scale the contribution from one spatial subgrid to estimate the full update."""
    gy, gx = grid
    row, col = divmod(phase, gx)
    sampled = signal[..., row::gy, col::gx]
    if not sampled.numel():
        return conv_weight_update(x, signal, conv)
    sy, sx = conv.stride
    py, px = conv.padding
    stride = (sy * gy, sx * gx)
    if phase == 0:
        source, padding = x, conv.padding
    else:
        source = F.pad(x, (px, px, py, py))[..., row * sy:, col * sx:]
        padding = (0, 0)
    result = torch.nn.grad.conv2d_weight(source, conv.weight.shape, sampled, stride=stride,
                                         padding=padding, dilation=conv.dilation, groups=conv.groups)
    return result.mul_(gy * gx)


class CreditUpdateBudget:
    """Two full updates per eight batches and cheaper sampled updates in between.

    The fixed control spends its second full update on batch five. The credit
    policy can spend it earlier when the preceding update has low signed credit
    on its own batch. An entire partial block uses the fixed policy in both arms.
    """
    window = 8

    def __init__(self, layers, mode, seed):
        self.layers = tuple(layers)
        self.mode = mode
        self.rng = random.Random(seed)
        self.history = {i: deque(maxlen=31) for i in layers}
        self.last_actions = {}
        self.pending_credit = {}
        self.extra_before = {}
        self.spent = set()
        self.full_counts = {i: 0 for i in layers}
        self.sampled_counts = {i: 0 for i in layers}

    def begin_step(self, batch, batches):
        self.offset = batch % self.window
        self.credit_window = self.mode == "credit" and batch // self.window < batches // self.window
        if self.offset == 0:
            self.spent.clear()
        self.phases = {i: self.rng.randrange(4) for i in self.layers}
        # Make at most one device-to-host transfer, and only if a decision is due.
        eligible = [i for i in self.pending_credit if i not in self.spent]
        if self.credit_window and 2 <= self.offset < self.window - 1 and eligible:
            for i, value in zip(eligible, torch.stack([self.pending_credit[i] for i in eligible]).tolist()):
                self.history[i].append(value)
        self.pending_credit.clear()
        self.last_decisions = {}

    def weight_update(self, i, x, signal, conv):
        if i not in self.phases or min(signal.shape[-2:]) < 2:
            return conv_weight_update(x, signal, conv)
        score = None
        full = self.offset in (0, 4)
        if self.credit_window and self.offset != 0:
            values = self.history[i]
            if len(values) >= 4:
                ordered = sorted(values)
                score = values[-1]
                threshold = ordered[(len(ordered) - 1) // 4]
                low = score < threshold
            else:
                low = self.offset == 4
            full = i not in self.spent and self.offset >= 2 and (low or self.offset == self.window - 1)
            if full:
                self.spent.add(i)
        self.last_decisions[i] = {"full": full, "phase": None if full else self.phases[i], "credit": score}
        if full:
            self.full_counts[i] += 1
            grad = conv_weight_update(x, signal, conv)
        else:
            self.sampled_counts[i] += 1
            grad = sampled_weight_update(x, signal, conv, self.phases[i])
        if self.credit_window and i not in self.spent and 1 <= self.offset < self.window - 2:
            action = self.last_actions.get(i)
            if action is not None:
                # Neuron Games uses sensitivity to utility. Here the optimizer
                # minimizes loss, so negate the derivative before scoring progress.
                credit = shapley_values(-grad.flatten(1), action.flatten(1)).sum()
                self.pending_credit[i] = credit / (grad.norm() * action.norm()).clamp_min(1e-12)
        return grad

    def before_step(self, modules, feedback_before):
        if self.credit_window and self.offset < self.window - 2:
            self.extra_before = {i: modules[i].weight.detach().clone() for i in self.layers
                                 if i not in feedback_before and i not in self.spent}

    def after_step(self, modules, feedback_before):
        if self.credit_window and self.offset < self.window - 2:
            before = feedback_before | self.extra_before
            self.last_actions = {i: modules[i].weight.detach() - before[i] for i in self.layers
                                 if i in before and i not in self.spent}
        else:
            self.last_actions.clear()
        self.extra_before.clear()


class FaithfulCreditBudget:
    """Use half-grid updates when recent audits preserve the update and its credit."""
    audit_period = 16
    direction_floor = 0.80
    credit_floor = 0.70

    def __init__(self, layers, seed, schedule=None):
        self.layers = tuple(layers)
        self.rng = random.Random(seed)
        self.offsets = {i: k * self.audit_period // len(layers) for k, i in enumerate(layers)}
        self.schedule = None if schedule is None else {i: frozenset(schedule[i]) for i in layers}
        if self.schedule is not None and any(
            self.is_audit(i, step) for i, steps in self.schedule.items() for step in steps
        ):
            raise ValueError("matched half-grid schedule must leave audit steps full")
        self.step = -1
        self.quality = {}
        self.pending_quality = {}
        self.last_actions = {}
        self.extra_before = {}
        self.full_counts = dict.fromkeys(layers, 0)
        self.sampled_counts = dict.fromkeys(layers, 0)

    def is_audit(self, i, step):
        return step == 0 or step % self.audit_period == self.offsets[i]

    def begin_step(self, batch, batches):
        self.step += 1
        self.last_decisions = {}
        self.phases = {i: self.rng.randrange(4) for i in self.layers}
        if self.pending_quality:
            for i, (direction, credit) in zip(
                self.pending_quality, torch.stack(list(self.pending_quality.values())).tolist()
            ):
                self.quality[i] = (direction, credit)
            self.pending_quality.clear()

    def weight_update(self, i, x, signal, conv):
        if i not in self.phases or min(signal.shape[-2:]) < 2:
            return conv_weight_update(x, signal, conv)
        audit = self.is_audit(i, self.step)
        direction, credit = self.quality.get(i, (0.0, 0.0))
        if self.schedule is None:
            half = not audit and direction >= self.direction_floor and credit >= self.credit_floor
        else:
            half = not audit and self.step in self.schedule[i]

        def sample():
            phase = self.phases[i]
            grid = (2, 1) if phase < 2 else (1, 2)
            return sampled_weight_update(x, signal, conv, phase % 2, grid=grid)

        if half:
            grad = sample()
            self.sampled_counts[i] += 1
        else:
            grad = conv_weight_update(x, signal, conv)
            self.full_counts[i] += 1
        if audit:
            sampled = sample()
            other_half = 2 * grad - sampled
            direction_scores = [F.cosine_similarity(g.flatten(), grad.flatten(), dim=0)
                                for g in (sampled, other_half)]
            direction_score = torch.stack(direction_scores).mean()
            # With no preceding action, use gradient alignment until the next audit.
            action = self.last_actions.get(i)
            credit_score = direction_score
            if action is not None:
                action = action.flatten(1)
                full_credit = shapley_values(-grad.flatten(1), action)
                half_credit = shapley_values(-sampled.flatten(1), action)
                other_credit = 2 * full_credit - half_credit
                credit_score = torch.stack([
                    F.cosine_similarity(c, full_credit, dim=0) for c in (half_credit, other_credit)
                ]).mean()
            self.pending_quality[i] = torch.stack((direction_score, credit_score))
        self.last_decisions[i] = {"full": not half, "audit": audit, "phase": self.phases[i] if half else None,
                                  "direction": direction, "credit": credit}
        return grad

    def before_step(self, modules, feedback_before):
        self.extra_before = {i: modules[i].weight.detach().clone() for i in self.layers
                             if i not in feedback_before and self.is_audit(i, self.step + 1)}

    def after_step(self, modules, feedback_before):
        before = feedback_before | self.extra_before
        self.last_actions = {i: modules[i].weight.detach() - before[i] for i in self.layers
                             if i in before and self.is_audit(i, self.step + 1)}
        self.extra_before.clear()
