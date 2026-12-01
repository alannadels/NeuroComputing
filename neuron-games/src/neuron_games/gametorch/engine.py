"""Record the model's own forward pass with hooks; replace backward with our rule."""
from __future__ import annotations

import torch
from torch import nn

from ..cnn.local_rule import _BN, _WEIGHTED, LocalRule


class GameTorch:
    """Attach our rule to a model (and optionally its optimizer).

    rule_kw go to LocalRule: path, feedback, decay, mu, seed, scale, trainable.
    """

    def __init__(self, model: nn.Sequential, optimizer: torch.optim.Optimizer | None = None,
                 keep: float = 1.0, gate_norm: str = "kept", gate_bn: str = "kept", **rule_kw):
        if not isinstance(model, nn.Sequential):
            raise TypeError("gametorch currently supports nn.Sequential models")
        self.model, self.keep, self.gate_norm, self.gate_bn = model, keep, gate_norm, gate_bn
        self.rule = LocalRule(model, **rule_kw)
        # The forward pass needs no autograd graph: our rule writes .grad itself.
        # (The optimizer still updates every parameter it was given.)
        for p in model.parameters():
            p.requires_grad_(False)
        self.mods = self.rule.mods
        self._saved: list = [None] * len(self.mods)
        self._versions: dict = {}
        self._activity = None
        self._handles = []
        for i, m in enumerate(self.mods):
            if isinstance(m, nn.MaxPool2d):
                m.return_indices = True            # its own kernel also returns the max positions
            if not isinstance(m, (*_WEIGHTED, *_BN, nn.ReLU, nn.MaxPool2d, nn.Flatten,
                                  nn.Identity, nn.Dropout)):
                raise TypeError(f"no gametorch rule for {type(m).__name__}")
            self._handles.append(m.register_forward_hook(self._hook(i)))
        # BatchNorm batch statistics: read back from the running-statistics update the
        # BatchNorm kernel already makes (no second pass over the activations).
        self._bns = [m for m in self.mods if isinstance(m, _BN)]
        self._bn_idx = [i for i, m in enumerate(self.mods) if isinstance(m, _BN)]
        self._rs = None
        self._handles.append(model.register_forward_pre_hook(self._snap_running_stats))
        self._before = None
        if optimizer is not None:
            self._handles.append(optimizer.register_step_pre_hook(self._pre_step))
            self._handles.append(optimizer.register_step_post_hook(self._post_step))

    # ---------------------------------------------------------------- recording
    @torch.no_grad()
    def _snap_running_stats(self, model, inp):
        if not model.training or not self._bns:
            return
        cur = [t for m in self._bns for t in (m.running_mean, m.running_var)]
        if any(t is None for t in cur):
            self._rs = None
            return
        if self._rs is None or len(self._rs) != len(cur):
            self._rs = [torch.empty_like(t) for t in cur]
        torch._foreach_copy_(self._rs, cur)

    def _bn_from_running(self, m) -> bool:
        return self._rs is not None and m.track_running_stats and bool(m.momentum)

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

    def _hook(self, i: int):
        rule = self.rule

        def hook(m, inp, out):
            if isinstance(m, nn.MaxPool2d):
                out, idx = out
                if m.training:
                    self._saved[i] = (idx, inp[0].shape[-2:])
                return out                          # the rest of the model sees a plain tensor
            if not m.training:
                return None
            x = inp[0]
            if isinstance(m, _WEIGHTED):
                self._saved[i] = x
            elif isinstance(m, _BN):
                if self._bn_from_running(m):
                    self._saved[i] = (x, None, None)     # statistics filled in after the forward
                else:
                    dims = (0,) if x.dim() == 2 else (0, 2, 3)
                    with torch.no_grad():
                        var, mean = torch.var_mean(x, dims, correction=0)
                    self._saved[i] = (x, mean, (var + m.eps).rsqrt())
            elif isinstance(m, nn.ReLU):
                # Keep a reference to the output, as autograd does (no mask kernel);
                # its version counter catches a later in-place change.
                self._saved[i] = out
                self._versions[i] = out._version
                if rule.mu:
                    a = out.detach().mean()
                    self._activity = a if self._activity is None else self._activity + a
            elif isinstance(m, nn.Flatten):
                self._saved[i] = x.shape
            return None

        return hook

    # ---------------------------------------------------------------- loss
    def cross_entropy(self, logits: torch.Tensor, targets: torch.Tensor) -> "GameLoss":
        saved, activity = self._saved, self._activity
        self._saved, self._activity = [None] * len(self.mods), None
        self._finish_bn_stats(saved)             # before any other forward moves the running stats
        return GameLoss(self, logits, targets, saved, activity)

    def _run_rule(self, logits, saved, targets, activity) -> int:
        for i, v in self._versions.items():
            t = saved[i]
            if t is not None and t._version != v:
                raise RuntimeError(f"the output of layer {i} ({type(self.mods[i]).__name__}) was "
                                   "modified in place after the forward; our backward needs it")
        out = self.rule.compute_grads(logits, saved, targets, activity, keep=self.keep,
                                      gate_norm=self.gate_norm, gate_bn=self.gate_bn)
        self.last_sel = out["sel"]              # rows that learned (None = all); for telemetry
        return out["kept"]

    def probe_ungated_feedback(self, loss: "GameLoss") -> dict:
        """Inspect upstream grads with feedback enabled, without consuming this loss."""
        gates, mark = self.rule.feedback_send_gates, self.rule.mark
        measured_index = next(iter(gates))
        original_grads = [(p, p.grad) for p in self.model.parameters()]
        self.rule.feedback_send_gates, self.rule.mark = {}, None
        try:
            self.rule.compute_grads(loss.logits, loss._saved.copy(), loss.targets, loss._activity,
                                    keep=self.keep, gate_norm=self.gate_norm, gate_bn=self.gate_bn)
            return {i: self.mods[i].weight.grad for i in self.rule.weighted
                    if i < measured_index and self.mods[i].weight.grad is not None}
        finally:
            self.rule.feedback_send_gates, self.rule.mark = gates, mark
            for p, grad in original_grads:
                p.grad = grad

    def relu_masks(self, loss: "GameLoss") -> list:
        """The recorded ReLU masks of this loss's forward (call before backward frees them)."""
        return [loss._saved[i] for i in self.rule.relus]

    # ---------------------------------------------------------------- KP
    def _pre_step(self, opt, args, kwargs):
        self._before = self.rule.snapshot()

    def _post_step(self, opt, args, kwargs):
        if self._before is not None:
            self.rule.after_step(self._before)
            self._before = None

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        for m in self.mods:
            if isinstance(m, nn.MaxPool2d):
                m.return_indices = False


class GameLoss:
    """Cross-entropy whose .backward() runs our rule instead of autograd."""

    def __init__(self, gt: GameTorch, logits, targets, saved, activity):
        self.gt, self.logits, self.targets = gt, logits.detach(), targets
        self._saved, self._activity = saved, activity
        with torch.no_grad():
            self.value = torch.nn.functional.cross_entropy(self.logits, targets)
        self.kept = None

    def backward(self) -> None:
        if self._saved is None:
            raise RuntimeError("backward() already called for this loss")
        self.kept = self.gt._run_rule(self.logits, self._saved, self.targets, self._activity)
        self._saved = None

    def item(self) -> float:
        return float(self.value)

    def detach(self) -> torch.Tensor:
        return self.value

    def __float__(self) -> float:
        return float(self.value)


def attach(model: nn.Module, optimizer: torch.optim.Optimizer | None = None, graph: bool | None = None,
           **kw):
    """nn.Sequential -> the chain engine; anything else (or graph=True) -> the torch.fx
    graph engine (residual adds, reused modules, functional flatten)."""
    if graph is None:
        graph = not isinstance(model, nn.Sequential)
    if graph:
        from .graph import GraphGameTorch
        kw.pop("path", None)
        kw.pop("trainable", None)
        return GraphGameTorch(model, optimizer, **kw)
    return GameTorch(model, optimizer, **kw)
