"""Training telemetry: what happens inside each step, not just per epoch.

Turned on with `--telemetry`. A run without it is unchanged. With it, the
run folder gets `telemetry.jsonl` (one line per logged step) and
`telemetry_summary.json`. Four kinds of measurement:

- timing (every step): GPU time of each phase of the step (forward, our
  backward or autograd's, optimizer step, Kolen-Pollack update; for Selective
  Backprop also the selection forward), from CUDA events. For our rule the
  backward is also split by layer type (Conv2d, BatchNorm2d, ReLU, ...).
- layers (every `layer_every` steps): per weighted layer the gradient size and
  the size of the weight change relative to the weight (|dW| / |W|), the
  fraction of ReLU outputs that are on and of channels that are off for the
  whole batch, and the training loss of the step.
- gradient quality (our rule, every `grad_every` steps): how our update
  compares with the true gradient of the same loss, per layer: cosine
  (1 = same direction) and size ratio. Two references:
    "masked": the loss of the kept samples, with BatchNorm statistics from the
              whole batch (the forward our rule actually ran);
    "subset": the loss of the kept samples, with a fresh forward on them only
              (what Selective Backprop computes).
  The reference uses autograd on a separate copy of the network. It only
  measures; it never changes the update. Its autograd calls are counted
  separately (`reference_autograd_calls`), so the audit that our rule itself
  makes no autograd calls still holds.
- feedback (every `grad_every` steps): cosine between B and W per layer.
"""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_WEIGHTED = (nn.Conv2d, nn.Linear)
_BN = (nn.BatchNorm1d, nn.BatchNorm2d)


class Telemetry:
    def __init__(self, run_dir, net: nn.Sequential, device, layer_every: int = 10,
                 grad_every: int = 50):
        self.net, self.device = net, device
        self.layer_every, self.grad_every = layer_every, grad_every
        self.cuda = device.type == "cuda"
        self.path = Path(run_dir) / "telemetry.jsonl"
        self.path.write_text("")
        self._f = self.path.open("a")
        self.names = {i: f"{i}:{type(m).__name__}" for i, m in enumerate(net)}
        self.weighted = [i for i, m in enumerate(net) if isinstance(m, _WEIGHTED)]
        self.step = 0
        self.epoch = 0
        self.reference_autograd_calls = 0
        self.counted_calls = 0                     # reference calls already subtracted by the runner
        self._ev: list = []                       # (label, event) for the current step
        self._phase_ms = defaultdict(float)       # totals over the run
        self._layer_ms = defaultdict(float)
        self._n_steps = 0
        self._row: dict = {}
        self._w_before = None

    # ------------------------------------------------------------ scheduling
    def layer_step(self) -> bool:
        return self.step % self.layer_every == 0

    def grad_step(self) -> bool:
        return self.step % self.grad_every == 0

    # ------------------------------------------------------------ timing
    def _event(self):
        if not self.cuda:
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(self, epoch: int) -> None:
        self.epoch = epoch
        self._ev = [("start", self._event())]
        self._row = {"step": self.step, "epoch": epoch}
        if self.layer_step():
            self._w_before = {i: self.net[i].weight.detach().clone() for i in self.weighted}

    def mark(self, label: str) -> None:
        """End of a phase. Labels starting with 'bwd.' are layer types inside our backward."""
        self._ev.append((label, self._event()))

    def end(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
            phases, layers = defaultdict(float), defaultdict(float)
            for (_, a), (label, b) in zip(self._ev, self._ev[1:]):
                ms = a.elapsed_time(b)
                if label.startswith("bwd."):
                    operation = label[4:]
                    layers[operation] += ms
                    if "/" in operation:
                        layers[operation.split("/", 1)[0]] += ms
                    phases["backward"] += ms
                else:
                    phases[label] += ms
            for k, v in phases.items():
                self._phase_ms[k] += v
            for k, v in layers.items():
                self._layer_ms[k] += v
            self._row["ms"] = {k: round(v, 3) for k, v in phases.items()}
            if layers:
                self._row["backward_ms_by_layer"] = {k: round(v, 3) for k, v in layers.items()}
        self._n_steps += 1
        if self.layer_step() and self._w_before is not None:
            upd = {}
            for i in self.weighted:
                w0 = self._w_before[i]
                upd[self.names[i]] = float((self.net[i].weight.detach() - w0).norm() / (w0.norm() + 1e-12))
            self._row["update_ratio"] = upd
            self._w_before = None
        if len(self._row) > 3 or self.layer_step() or self.grad_step():
            self._f.write(json.dumps(self._row) + "\n")
            self._f.flush()
        self.step += 1

    # ------------------------------------------------------------ layer stats
    @torch.no_grad()
    def relu_stats(self, masks: list) -> None:
        """masks: boolean 'output > 0' tensors, one per ReLU, in network order."""
        if not self.layer_step():
            return
        on, dead = [], []
        for m in masks:
            if m.dtype != torch.bool:
                m = m > 0
            on.append(float(m.float().mean()))
            dims = [d for d in range(m.dim()) if d != 1]
            dead.append(float((~m.any(dim=dims) if dims else ~m).float().mean()))
        self._row["relu_on"] = [round(v, 4) for v in on]
        self._row["relu_dead_channels"] = [round(v, 4) for v in dead]

    @torch.no_grad()
    def grad_stats(self, loss: float, kept: int) -> None:
        if not self.layer_step():
            return
        g = {}
        for i in self.weighted:
            w = self.net[i].weight
            if w.grad is not None:
                g[self.names[i]] = float(w.grad.norm() / (w.norm() + 1e-12))
        self._row["loss"] = float(loss)
        self._row["kept"] = int(kept)
        self._row["grad_over_weight"] = g

    # ------------------------------------------------------------ gradient quality
    def reference(self, x: torch.Tensor, y: torch.Tensor, sel, counterfactual=None) -> None:
        """Compare the .grad our rule just wrote with autograd's gradient (on a copy)."""
        if not self.grad_step():
            return
        ours = {i: self._param_grads(self.net[i]) for i in range(len(self.net))
                if isinstance(self.net[i], _WEIGHTED + _BN)}
        out, probe = {}, {}
        for kind in ("masked", "subset"):
            ref = self._copy_without_hooks()
            ref.train()
            for p in ref.parameters():
                p.requires_grad_(True)
                p.grad = None
            if kind == "masked" or sel is None:
                logits = ref(x)
                if sel is not None:
                    logits, yy = logits[sel], y[sel]
                else:
                    yy = y
            else:
                logits, yy = ref(x[sel]), y[sel]
            loss = F.cross_entropy(logits, yy)
            params = [p for i in ours for p in self._params(ref[i])]
            grads = torch.autograd.grad(loss, params)
            self.reference_autograd_calls += 1
            k, per = 0, {}
            for i, mine in ours.items():
                n = len(mine)
                theirs = grads[k:k + n]
                k += n
                a = mine[0]
                b = theirs[0]
                if counterfactual is not None and i in counterfactual:
                    update = counterfactual[i].flatten()
                    exact = b.flatten()
                    weight_norm = self.net[i].weight.detach().norm().clamp_min(1e-12)
                    probe[self.names[i]] = {
                        "kp_update_over_weight": float(update.norm() / weight_norm),
                        "bp_update_over_weight": float(exact.norm() / weight_norm),
                        "cos_vs_bp": float(F.cosine_similarity(update, exact, dim=0)),
                        "dot_vs_bp": float(torch.dot(update, exact)),
                    }
                if a is None:
                    continue
                per[self.names[i]] = {"cos": round(float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)), 4),
                                      "size": round(float(a.norm() / (b.norm() + 1e-12)), 4)}
            out[kind] = per
            if sel is None:
                break
        self._row["grad_vs_true"] = out
        if probe:
            self._row["feedback_counterfactual"] = probe

    def credit_updates(self, budget) -> None:
        self._row["credit_update_budget"] = {
            self.names[i]: decision for i, decision in budget.last_decisions.items()
        }

    def feedback_send(self, gates) -> None:
        if len(gates) == 1:
            self._row["feedback_send"] = next(iter(gates.values())).last_decision
        else:
            self._row["feedback_send_by_layer"] = {
                self.names[i]: gate.last_decision for i, gate in gates.items()
            }
        self._row["received_credit"] = {
            self.names[i]: self.net[i].weight.grad is not None for i in self.weighted
        }

    def alignment(self, rule) -> None:
        if rule is not None and self.grad_step():
            self._row["b_vs_w"] = {self.names[i]: round(v, 4) for i, v in rule.alignment().items()}

    def _copy_without_hooks(self) -> nn.Module:
        """Deep copy of the network without gametorch's recording hooks (the copy must
        not feed them, and they hold references that cannot be copied)."""
        mods = list(self.net.modules())
        saved = [(m._forward_hooks, m._forward_pre_hooks) for m in mods]
        pools = [m for m in mods if isinstance(m, nn.MaxPool2d) and m.return_indices]
        try:
            for m in mods:
                m._forward_hooks, m._forward_pre_hooks = type(m._forward_hooks)(), type(m._forward_pre_hooks)()
            for m in pools:
                m.return_indices = False
            return copy.deepcopy(self.net)
        finally:
            for m, (h, ph) in zip(mods, saved):
                m._forward_hooks, m._forward_pre_hooks = h, ph
            for m in pools:
                m.return_indices = True

    @staticmethod
    def _params(m):
        return [m.weight] + ([m.bias] if getattr(m, "bias", None) is not None else [])

    def _param_grads(self, m):
        return [p.grad for p in self._params(m)]

    # ------------------------------------------------------------ summary
    def close(self) -> dict:
        self._f.close()
        n = max(self._n_steps, 1)
        summary = {"steps": self._n_steps,
                   "mean_ms_per_step_by_phase": {k: round(v / n, 3) for k, v in self._phase_ms.items()},
                   "mean_backward_ms_by_layer_type": {k: round(v / n, 3) for k, v in self._layer_ms.items()},
                   "reference_autograd_calls": self.reference_autograd_calls}
        (self.path.parent / "telemetry_summary.json").write_text(json.dumps(summary, indent=2))
        return summary
