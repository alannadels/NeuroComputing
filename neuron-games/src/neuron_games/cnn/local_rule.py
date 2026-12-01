"""Our no-backprop rule for a plain CNN (nn.Sequential of Conv2d, BatchNorm,
ReLU, MaxPool2d, Flatten, Linear). It replaces `loss.backward()`: it fills
`param.grad` for every trainable parameter, then the usual optimizer step runs.

Same rule as the fully connected network (learning_rule.py), with the spiking
parts removed (one forward pass, ReLU instead of LIF):

    dW = signal_at_layer_output x local_derivative x layer_input

- Linear:   dW = sig^T x                      (as before)
- Conv2d:   dW[o, i, kh, kw] = sum over batch and positions of
            sig[o, p] * x[i, p + (kh, kw)]    (the same product; the kernel is
            shared across positions, so the sum runs over them too)
- BatchNorm: dgamma = sum sig * xhat, dbeta = sum sig (its own statistics only)
- ReLU:     local derivative 1[x > 0]
- MaxPool:  no weights; the signal returns to the input that was the max

How the signal reaches each layer (`path`):

- "layerwise": one layer at a time, through feedback weights B with the same
  shape as the forward weights: Linear sig_below = sig @ B, Conv2d
  sig_below = conv_transpose2d(sig, B). BatchNorm, ReLU and MaxPool pass it
  using only their own local quantities. B is never W^T.
- "direct": the output error e reaches every ReLU directly through its own
  fixed random matrix D (sig = e @ D), as our fully connected default does.
  The top ReLU (the one feeding the last Linear) gets e through that layer's B,
  so with one hidden layer both paths coincide, as in the FC code.

Feedback learning (`feedback`):

- "kolen_pollack": after the optimizer step, each B whose forward weight W was
  used gets the same change W took, and both decay:
      W <- W - d * W_before,   B <- (1 - d) B + (W_after - W_before)
  so B - W shrinks by (1 - d) per step and B comes to match W
  (Kolen & Pollack 1994; Akrout et al. 2019). Same as random_feedback.py.
- "random": B fixed (feedback alignment).

`b_init` sets B at the start: "random" (uniform, PyTorch's init scale) or
"sign" (the same random sizes with W's signs at init; sign-concordant
feedback, Liao, Leibo & Poggio 2016). It only changes the starting B.
- "symmetric": B = W at all times (B is set to W after every step). A
  diagnostic control, not biologically plausible: with it our signal is
  backprop's, so any remaining difference from the true gradient comes from
  something else (e.g. surprise gating's handling of BatchNorm).

Energy term: mu * sum over ReLU layers of mean(activation), the activity
analogue of the spike cost; its derivative mu / numel enters at each ReLU
output. No autograd anywhere: callers run this inside guard.forbid_autograd().

Surprise gating (`keep` < 1, the third factor): after the forward pass each
sample's surprise is the size of its output error |softmax - onehot|. Only
the `keep` fraction of most-surprised samples send a signal down and change
weights; the rest cause no plasticity this step. The kept rows are gathered
into a smaller batch, so the feedback pass and the weight updates cost
proportionally less. BatchNorm keeps the full-batch statistics of the forward
pass (no second forward is needed).

`gate_norm` sets what the kept errors are averaged over:
- "kept" (default): divide by the number of kept samples, so a gated step is
  as large as an ungated one (the update is the mean over the learners).
- "full": divide by the full batch size; the samples that did not learn count
  as zero error. A gated step shrinks in proportion to `keep`. This matches a
  three-factor rule, where each event changes the weights by its own surprise
  and unsurprising events contribute nothing.

`gate_bn` sets BatchNorm's backward for the kept rows:
- "kept" (default): PyTorch's batch-norm backward on the kept rows alone. It
  subtracts the averages of the signal over the kept rows, although the
  forward normalized with the whole batch: at keep = 0.3 it subtracts about
  n / k = 3.4x too much.
- "full": the batch-norm backward formula (Ioffe & Szegedy 2015) with the
  unkept rows' signal set to zero: sums over the kept rows, divided by the
  full batch size. Exact for the kept rows (the test checks it against
  autograd). The unkept rows' own signal, which their batch statistics would
  also receive, is still dropped; that is what saves their backward work.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

_WEIGHTED = (nn.Conv2d, nn.Linear)
_BN = (nn.BatchNorm1d, nn.BatchNorm2d)


def _bound(w: torch.Tensor) -> float:
    """Same scale as PyTorch's default init of that layer (kaiming-uniform, a=sqrt(5))."""
    fan_in = w[0].numel()
    return 1.0 / math.sqrt(fan_in)


def conv_weight_update(x: torch.Tensor, sig: torch.Tensor, m: nn.Conv2d) -> torch.Tensor:
    """sum over batch and positions of sig[o, p] * x[i, p + offset]: [C_out, C_in, kh, kw].

    Computed with torch.nn.grad.conv2d_weight, which is this correlation as a
    single cuDNN call (no autograd graph or backward pass is involved; the
    tests check it against the explicit unfold + matmul form)."""
    return torch.nn.grad.conv2d_weight(x, m.weight.shape, sig, stride=m.stride,
                                       padding=m.padding, dilation=m.dilation, groups=m.groups)


def conv_weight_update_unfold(x: torch.Tensor, sig: torch.Tensor, m: nn.Conv2d) -> torch.Tensor:
    """Explicit form of conv_weight_update: unfold input patches, one matmul."""
    cols = F.unfold(x, m.kernel_size, dilation=m.dilation, padding=m.padding, stride=m.stride)
    s = sig.flatten(2)                                         # [N, C_out, L]
    g = torch.einsum("nol,nil->oi", s, cols)                   # [C_out, C_in*kh*kw]
    return g.view(m.weight.shape)


def maxpool_route(sig: torch.Tensor, idx: torch.Tensor, in_hw) -> torch.Tensor:
    """Send each pooled signal back to the input position that was the max.
    Sums when overlapping windows picked the same position (max_unpool2d would
    overwrite instead)."""
    n, c = sig.shape[:2]
    h, w = in_hw
    out = sig.new_zeros(n, c, h * w)
    out.scatter_add_(2, idx.flatten(2), sig.flatten(2))
    return out.view(n, c, h, w)


def bn_backward_rows(dy: torch.Tensor, x: torch.Tensor, mean: torch.Tensor, invstd: torch.Tensor,
                     gamma, n_full: int):
    """BatchNorm backward for a subset of the batch's rows, with the other rows'
    signal zero: (dx for these rows, dgamma, dbeta). mean / invstd are the
    full-batch statistics of the forward; averages divide by the full count."""
    dims = (0,) if x.dim() == 2 else (0, 2, 3)
    shape = (1, -1) if x.dim() == 2 else (1, -1, 1, 1)
    count = n_full * (1 if x.dim() == 2 else x.shape[2] * x.shape[3])
    istd = invstd.view(shape)
    xhat = (x - mean.view(shape)) * istd
    dbeta = dy.sum(dims)
    dgamma = (dy * xhat).sum(dims)
    g = gamma.view(shape) if gamma is not None else 1.0
    dxhat = dy * g
    dx = istd * (dxhat - (dxhat.sum(dims) / count).view(shape)
                 - xhat * ((dxhat * xhat).sum(dims) / count).view(shape))
    return dx, dgamma, dbeta


def conv_feedback(sig: torch.Tensor, B: torch.Tensor, m: nn.Conv2d, in_shape,
                  *, groups: int | None = None) -> torch.Tensor:
    """Signal for the layer below: transposed conv of sig with feedback kernel B."""
    h_in, w_in = in_shape[-2:]
    sh, sw = m.stride
    ph, pw = m.padding
    dh, dw = m.dilation
    kh, kw = m.kernel_size
    oph = h_in - ((sig.shape[-2] - 1) * sh - 2 * ph + dh * (kh - 1) + 1)
    opw = w_in - ((sig.shape[-1] - 1) * sw - 2 * pw + dw * (kw - 1) + 1)
    return F.conv_transpose2d(sig, B, stride=m.stride, padding=m.padding,
                              output_padding=(oph, opw), groups=m.groups if groups is None else groups,
                              dilation=m.dilation)


def supports_coarse_feedback(m: nn.Conv2d) -> bool:
    """A stride-one convolution that preserves both spatial dimensions."""
    return (m.stride == (1, 1) and not isinstance(m.padding, str)
            and all(2 * p == d * (k - 1) for p, d, k in zip(m.padding, m.dilation, m.kernel_size)))


def coarse_conv_feedback(sig: torch.Tensor, B: torch.Tensor, m: nn.Conv2d, in_shape) -> torch.Tensor:
    """Send a spatially coarser signal through the same learned feedback weights."""
    pooled = F.avg_pool2d(sig, kernel_size=2, stride=2, ceil_mode=True)
    coarse = conv_feedback(pooled, B, m, pooled.shape)
    height, width = in_shape[-2:]
    return F.interpolate(coarse, scale_factor=2, mode="nearest")[..., :height, :width]


class MessageCreditGate:
    """Audit the immediate receiving convolution using its last actual weight change."""

    skips = 0

    def __init__(self, sender, receiver, dynamic, tolerance=0.20):
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("credit tolerance must be finite and nonnegative")
        self.tolerance = tolerance
        self.sender, self.receiver, self.dynamic = sender, receiver, dynamic
        self.step, self.next_check, self.interval = 0, 1, 1
        self.full, self.reduced = True, 0
        self.previous = None
        self.audits = []

    def snapshot(self, mods):
        if self.step == self.next_check:
            self.previous = mods[self.receiver].weight.detach().clone()

    def receiver_gradient(self, signal, rule, saved):
        for i in range(self.sender - 1, self.receiver, -1):
            m, s = rule.mods[i], saved[i]
            if isinstance(m, nn.ReLU):
                if rule.mu:
                    signal = signal + rule.mu / s.numel()
                signal = signal * s if s.dtype == torch.bool else torch.ops.aten.threshold_backward(signal, s, 0)
            elif isinstance(m, nn.MaxPool2d):
                signal = maxpool_route(signal, *s)
            elif isinstance(m, _BN):
                x, mean, invstd = s
                signal = torch.ops.aten.native_batch_norm_backward(
                    signal, x, m.weight, m.running_mean, m.running_var, mean, invstd,
                    True, m.eps, [True, False, False])[0]
            else:
                raise ValueError(f"Unsupported message-credit path through {type(m).__name__}")
        return conv_weight_update(saved[self.receiver], signal, rule.mods[self.receiver])

    def credit(self, signal, rule, saved, action):
        from ..modulator.eligibility_shapley import shapley_values
        grad = self.receiver_gradient(signal, rule, saved)
        return shapley_values(-grad.flatten(1), action.flatten(1))

    def route(self, sig, rule, shape, saved):
        args = (sig, rule.B[self.sender], rule.mods[self.sender], shape)
        if self.step == self.next_check:
            full, coarse = conv_feedback(*args), coarse_conv_feedback(*args)
            action = rule.mods[self.receiver].weight - self.previous
            a = self.credit(full, rule, saved, action)
            b = self.credit(coarse, rule, saved, action)
            norm, diff, coarse_norm, cosine, flip_mass = torch.stack((
                a.norm(), (a-b).norm(), b.norm(), F.cosine_similarity(a, b, dim=0, eps=1e-30),
                (a.abs() * (a.sign() * b.sign() < 0)).sum() / a.abs().sum().clamp_min(1e-30)
            )).tolist()
            informative = norm > 0 and math.isfinite(norm) and math.isfinite(diff)
            ratio = diff / norm if informative else None
            choice = ratio is None or ratio > self.tolerance
            if self.dynamic:
                self.interval = min(32, 2*self.interval) if informative and self.audits and choice == self.full else 1
            else:
                self.interval = 16
            self.full = choice
            self.audits.append((self.step + 1, ratio, self.full, self.interval,
                                cosine if informative and coarse_norm > 0 else None,
                                coarse_norm / norm if informative else None,
                                flip_mass if informative else None))
            self.next_check += self.interval
            self.previous = None
            output = full if self.full else coarse
        else:
            output = conv_feedback(*args) if self.full else coarse_conv_feedback(*args)
        self.step += 1
        self.reduced += int(not self.full)
        self.last_decision = {"module_index": self.sender, "route": "full" if self.full else "coarse",
                              "sent": True, "reason": "receiver_credit"}
        return output


class LocalRule:
    def __init__(self, net: nn.Sequential, path: str = "layerwise",
                 feedback: str = "kolen_pollack", decay: float = 1e-4, mu: float = 0.0,
                 seed: int = 0, scale: float = 1.0, trainable: str = "all", b_init: str = "random"):
        if b_init not in ("random", "sign"):
            raise ValueError(f"unknown b_init {b_init!r}")
        if path not in ("layerwise", "direct"):
            raise ValueError(f"unknown path {path!r}")
        if feedback not in ("kolen_pollack", "random", "symmetric"):
            raise ValueError(f"unknown feedback {feedback!r}")
        if trainable not in ("all", "fc"):
            raise ValueError(f"unknown trainable {trainable!r}")
        self.net, self.path, self.feedback = net, path, feedback
        self.decay, self.mu, self.scale = decay, mu, scale
        self.mods = list(net)
        self.weighted = [i for i, m in enumerate(self.mods) if isinstance(m, _WEIGHTED)]
        self.relus = [i for i, m in enumerate(self.mods) if isinstance(m, nn.ReLU)]
        self.top_relu = self.relus[-1]
        # trainable="fc": only the modules after Flatten learn (frozen random conv control).
        flat = next((i for i, m in enumerate(self.mods) if isinstance(m, nn.Flatten)), -1)
        self.first_trainable = 0 if trainable == "all" else flat + 1
        self.gen = torch.Generator().manual_seed(seed)
        w0 = self.mods[self.weighted[0]].weight
        # B for every weighted layer except the first (nothing lies below it).
        self.B: dict[int, torch.Tensor] = {}
        for i in self.weighted[1:]:
            w = self.mods[i].weight
            b = (torch.rand(w.shape, generator=self.gen) * 2.0 - 1.0) * (scale * _bound(w))
            b = b.to(device=w.device, dtype=w.dtype)
            if b_init == "sign":
                # Same random sizes, but each entry takes the sign of W's entry at init
                # (sign-concordant feedback, Liao, Leibo & Poggio 2016). Only at init;
                # afterwards B learns by Kolen-Pollack as usual.
                b = b.abs() * torch.sign(w.detach())
            self.B[i] = b
            if feedback == "symmetric":
                self.B[i] = w.detach().clone()
        self.grouped_feedback = None
        self.plasticity_gate = None
        self.feedback_send_gates = {}
        self.credit_update_budget = None
        self.mark = None                         # telemetry: called after each layer of the backward
        self.D: dict[int, torch.Tensor] = {}     # direct path, created on first use
        self.device, self.dtype = w0.device, w0.dtype

    # ------------------------------------------------------------------ helpers
    def group_feedback(self, i: int, input_order: torch.Tensor, output_order: torch.Tensor) -> None:
        """Keep two equal blocks of one feedback kernel in grouped-convolution layout."""
        m = self.mods[i]
        if (self.grouped_feedback is not None or self.path != "layerwise"
                or self.feedback != "kolen_pollack" or not isinstance(m, nn.Conv2d)
                or m.groups != 1 or i not in self.B or i < self.first_trainable
                or m.in_channels % 2 or m.out_channels % 2):
            raise ValueError("grouping needs an unused, dense KP feedback kernel with even channels")
        inputs = input_order.to(self.device)
        outputs = output_order.to(self.device)
        if not (torch.equal(inputs.sort().values, torch.arange(m.in_channels, device=self.device))
                and torch.equal(outputs.sort().values, torch.arange(m.out_channels, device=self.device))):
            raise ValueError("feedback channel orders must be permutations")
        columns = inputs.view(2, 1, -1).expand(2, m.out_channels // 2, -1)
        columns = columns.reshape(m.out_channels, m.in_channels // 2)
        self.grouped_feedback = (i, inputs, outputs, inputs.argsort(), columns)
        self.B[i] = self._feedback_blocks(self.B[i])

    def _feedback_blocks(self, weight: torch.Tensor) -> torch.Tensor:
        _, _, outputs, _, columns = self.grouped_feedback
        return weight[outputs[:, None], columns]

    def _b_used(self, i: int) -> bool:
        """Is layer i's feedback B used to send a signal down?"""
        if i == self.weighted[0]:
            return False
        if self.path == "layerwise":
            return True
        return i == self.weighted[-1]          # direct: only the last layer's B

    def _direct(self, i: int, n_out: int, shape) -> torch.Tensor:
        if i not in self.D:
            n = int(torch.Size(shape[1:]).numel())
            d = (torch.rand(n_out, n, generator=self.gen) * 2.0 - 1.0) * (self.scale / math.sqrt(n))
            self.D[i] = d.to(device=self.device, dtype=self.dtype)
        return self.D[i]

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        """Train-mode forward through the same PyTorch layers, keeping only
        what the local updates need (the same things autograd would keep):

        - Conv2d / Linear: its input (a reference to the previous output, no copy)
        - BatchNorm: its input plus the batch mean and 1/std returned by
          PyTorch's own batch-norm kernel (no second statistics pass)
        - ReLU: a boolean mask of active units (1 byte per unit)
        - MaxPool2d: the max positions and the input size
        - Flatten: the input shape

        Returns (logits, saved, mean ReLU activity summed over layers)."""
        saved: list = [None] * len(self.mods)
        activity = None
        for i, m in enumerate(self.mods):
            if isinstance(m, _WEIGHTED):
                saved[i] = x
                x = m(x)
            elif isinstance(m, _BN):
                out, mean, invstd = torch.native_batch_norm(
                    x, m.weight, m.bias, m.running_mean, m.running_var, True, m.momentum, m.eps)
                if m.num_batches_tracked is not None:
                    m.num_batches_tracked.add_(1)
                saved[i] = (x, mean, invstd)
                x = out
            elif isinstance(m, nn.ReLU):
                x = torch.relu(x)
                saved[i] = x > 0
                if self.mu:
                    a = x.mean()
                    activity = a if activity is None else activity + a
            elif isinstance(m, nn.MaxPool2d):
                size = x.shape[-2:]
                x, idx = F.max_pool2d(x, m.kernel_size, m.stride, m.padding, m.dilation,
                                      m.ceil_mode, return_indices=True)
                saved[i] = (idx, size)
            elif isinstance(m, nn.Flatten):
                saved[i] = x.shape
                x = m(x)
            elif isinstance(m, (nn.Identity, nn.Dropout)):
                x = m(x)
            else:
                raise TypeError(f"no local rule for {type(m).__name__}")
        return x, saved, activity

    # ------------------------------------------------------------------ the rule
    @staticmethod
    def _select(m, s, idx):
        """Rows `idx` of what layer m saved (surprise gating)."""
        if isinstance(m, _BN):
            x, mean, invstd = s
            return (x[idx], mean, invstd)
        if isinstance(m, nn.MaxPool2d):
            pidx, size = s
            return (pidx[idx], size)
        if isinstance(m, nn.Flatten):
            return torch.Size((len(idx),) + tuple(s[1:]))
        return s[idx]

    @torch.no_grad()
    def compute_grads(self, logits: torch.Tensor, saved: list, targets: torch.Tensor,
                      activity=None, keep: float = 1.0, gate_norm: str = "kept",
                      gate_bn: str = "kept") -> dict:
        """Fill .grad of every trainable parameter. Frees each saved item once used.

        BatchNorm's local update (dgamma, dbeta, and the signal through it, from
        its own input, batch statistics and gamma) uses PyTorch's fused
        batch-norm kernel for that layer-local formula; no other layer's
        weights enter. The tests check it against the explicit formula.

        keep < 1: only the most-surprised fraction of samples learn (see module doc)."""
        n, n_out = logits.shape
        logp = logits.log_softmax(1)
        loss = -logp.gather(1, targets[:, None]).mean()
        err = logp.exp() - F.one_hot(targets, n_out).to(logits.dtype)
        sel = None
        if keep < 1.0:
            k = max(1, int(round(keep * n)))
            sel = err.norm(dim=1).topk(k).indices
            err = err[sel]
        if gate_norm not in ("kept", "full") or gate_bn not in ("kept", "full"):
            raise ValueError(f"unknown gate_norm {gate_norm!r} / gate_bn {gate_bn!r}")
        e = err / (n if gate_norm == "full" else err.shape[0])   # dCE/dlogits
        for p in self.net.parameters():
            p.grad = None

        sig = e
        for i in range(len(self.mods) - 1, self.first_trainable - 1, -1):
            m, s = self.mods[i], saved[i]
            saved[i] = None
            if sel is not None and s is not None:
                s = self._select(m, s, sel)
            if isinstance(m, nn.ReLU) and self.path == "direct" and i != self.top_relu:
                sig = (e @ self._direct(i, n_out, s.shape)).view(s.shape)
            if sig is None:                    # direct path: nothing arrives until the next ReLU
                continue
            if isinstance(m, nn.ReLU):
                if self.mu:
                    sig = sig + self.mu / s.numel()
                if s.dtype == torch.bool:
                    sig = sig * s
                else:                          # saved ReLU output: pass where it is > 0
                    sig = torch.ops.aten.threshold_backward(sig, s, 0)
            elif isinstance(m, nn.Linear):
                m.weight.grad = sig.t() @ s
                if m.bias is not None:
                    m.bias.grad = sig.sum(0)
                sig = sig @ self.B[i] if self._b_used(i) else None
            elif isinstance(m, nn.Conv2d):
                if self.plasticity_gate is None or self.plasticity_gate(i, s, sig):
                    if self.credit_update_budget is None:
                        m.weight.grad = conv_weight_update(s, sig, m)
                    else:
                        m.weight.grad = self.credit_update_budget.weight_update(i, s, sig, m)
                    if m.bias is not None:
                        m.bias.grad = sig.sum((0, 2, 3))
                if self.mark is not None:
                    self.mark(f"bwd.Conv2d/{i}/weight")
                gate = self.feedback_send_gates.get(i)
                if isinstance(gate, MessageCreditGate):
                    sig = gate.route(sig, self, s.shape, saved)
                    continue
                if gate is not None:
                    full = gate(sig)
                    if self.mark is not None:
                        self.mark(f"bwd.Conv2d/{i}/send_gate")
                    if not full:
                        sig = coarse_conv_feedback(sig, self.B[i], m, s.shape) if gate.coarse else None
                        if self.mark is not None and gate.coarse:
                            self.mark(f"bwd.Conv2d/{i}/coarse_feedback")
                        continue
                if self.grouped_feedback is not None and i == self.grouped_feedback[0]:
                    _, _, outputs, undo_inputs, _ = self.grouped_feedback
                    sig = conv_feedback(sig.index_select(1, outputs), self.B[i], m, s.shape,
                                        groups=2).index_select(1, undo_inputs)
                else:
                    sig = conv_feedback(sig, self.B[i], m, s.shape) if self._b_used(i) else None
                if self.mark is not None:
                    self.mark(f"bwd.Conv2d/{i}/feedback")
                continue
            elif isinstance(m, _BN):
                x, mean, invstd = s
                if sel is not None and gate_bn == "full":
                    g_in, g_w, g_b = bn_backward_rows(sig, x, mean, invstd,
                                                      m.weight if m.affine else None, n)
                else:
                    g_in, g_w, g_b = torch.ops.aten.native_batch_norm_backward(
                        sig, x, m.weight, m.running_mean, m.running_var, mean, invstd, True, m.eps,
                        [True, m.affine, m.affine])
                if m.affine:
                    m.weight.grad, m.bias.grad = g_w, g_b
                sig = g_in
            elif isinstance(m, nn.MaxPool2d):
                idx, size = s
                sig = maxpool_route(sig, idx, size)
            elif isinstance(m, nn.Flatten):
                sig = sig.view(s)
            if self.mark is not None:
                self.mark("bwd." + type(m).__name__)
        energy = self.mu * float(activity) if activity is not None else 0.0
        return {"loss": loss, "energy": energy, "logits": logits,
                "kept": n if sel is None else len(sel), "sel": sel}

    # ------------------------------------------------------------------ KP
    @torch.no_grad()
    def snapshot(self) -> dict:
        """W before the optimizer step, for every W whose B is updated. Copied into
        buffers allocated once (one batched copy per step)."""
        idx = [i for i in self.B if self._b_used(i) and i >= self.first_trainable
               and ((self.plasticity_gate is None and not self.feedback_send_gates)
                    or self.mods[i].weight.grad is not None)]
        if not hasattr(self, "_snap"):
            self._snap = {}
        for i in idx:
            if i not in self._snap:
                self._snap[i] = torch.empty_like(self.mods[i].weight)
        before = {i: self._snap[i] for i in idx}
        if before:
            torch._foreach_copy_(list(before.values()), [self.mods[i].weight.detach() for i in idx])
        for gate in self.feedback_send_gates.values():
            if isinstance(gate, MessageCreditGate):
                gate.snapshot(self.mods)
        if self.credit_update_budget is not None:
            self.credit_update_budget.before_step(self.mods, before)
        return before

    @torch.no_grad()
    def after_step(self, before: dict) -> None:
        """Kolen-Pollack: B takes the same change W took; both decay by d."""
        if not before or self.feedback == "random":
            return
        if self.feedback == "symmetric":
            for i, w_before in before.items():
                self.mods[i].weight.sub_(self.decay * w_before)
                self.B[i] = self.mods[i].weight.detach().clone()
        if self.feedback == "symmetric":
            return
        idx = list(before)
        ws = [self.mods[i].weight.detach() for i in idx]
        wb = [before[i] for i in idx]
        bs = [self.B[i] for i in idx]
        dense = [k for k, i in enumerate(idx)
                 if self.grouped_feedback is None or i != self.grouped_feedback[0]]
        if dense:
            delta = torch._foreach_sub([ws[k] for k in dense], [wb[k] for k in dense])
        if self.grouped_feedback is not None:
            k = idx.index(self.grouped_feedback[0])
            grouped_delta = self._feedback_blocks(ws[k]) - self._feedback_blocks(wb[k])
        torch._foreach_add_(ws, wb, alpha=-self.decay)  # W <- W - d W_before
        torch._foreach_mul_(bs, 1.0 - self.decay)       # B <- (1 - d) B + dW
        if dense:
            torch._foreach_add_([bs[k] for k in dense], delta)
        if self.grouped_feedback is not None:
            bs[k].add_(grouped_delta)
        if self.credit_update_budget is not None:
            self.credit_update_budget.after_step(self.mods, before)

    def step(self, x: torch.Tensor, targets: torch.Tensor, optimizer: torch.optim.Optimizer,
             keep: float = 1.0, gate_norm: str = "kept", gate_bn: str = "kept") -> dict:
        logits, saved, activity = self.forward(x)
        out = self.compute_grads(logits, saved, targets, activity, keep=keep, gate_norm=gate_norm,
                                 gate_bn=gate_bn)
        before = self.snapshot()
        optimizer.step()
        self.after_step(before)
        return out

    def alignment(self) -> dict:
        """cos(B, W) per layer whose B is used."""
        result = {}
        for i, b in self.B.items():
            if self._b_used(i):
                w = self.mods[i].weight.detach()
                if self.grouped_feedback is not None and i == self.grouped_feedback[0]:
                    w = self._feedback_blocks(w)
                result[i] = float(F.cosine_similarity(b.flatten(), w.flatten(), dim=0))
        return result

    def state_dict(self) -> dict:
        state = {"B": {i: b.cpu() for i, b in self.B.items()},
                 "D": {i: d.cpu() for i, d in self.D.items()}}
        if self.grouped_feedback is not None:
            i, inputs, outputs, _, _ = self.grouped_feedback
            state["grouped_feedback"] = {"module_index": i, "input_order": inputs.cpu(),
                                         "output_order": outputs.cpu()}
        return state
