"""Train and evaluate the plain CNN with backprop or with our local rule.

Both arms share everything except the weight-change step: same network,
data, per-channel normalization, augmentation, batch order, optimizer type
and schedule, and metrics.

- arm "bp":  loss.backward(); optimizer.step()
- arm "ng":  LocalRule.step (no autograd, run inside forbid_autograd and
             audited with count_autograd_calls: must be 0)

--matched-decay: the Kolen-Pollack step of "ng" shrinks every weight that has
feedback (all conv/linear weights but the first) by kp_decay per step,
W <- (1 - d) W_before + dW. With this flag "bp" gets exactly the same decay on
the same weights, so the two arms differ only in how dW is computed.

--gate-keep f < 1 (surprise gating): only the fraction f of samples with the
largest output error |softmax - onehot| learn each step.
- "ng": one forward on the whole batch; the kept rows are gathered and only
  they go through the feedback pass and weight updates.
- "bp": Selective Backprop (Jiang et al. 2019): a no-grad forward on the
  whole batch picks the samples (BatchNorm running statistics are not updated
  by it), then the usual forward + backward runs on the kept samples only;
  autograd cannot drop rows from a graph it has already built.

Three options for gated training, each off by default (one change each):
- --gate-norm full: average the kept errors over the full batch, not over the
  kept samples (both rules; for "bp" the loss is summed over the kept samples
  and divided by the batch size). A gated step shrinks in proportion to keep.
- --decay-schedule lr: the per-step decay (KP's d for ng, the matched decay for
  bp) is scaled each epoch by lr_t / lr_0, so it fades with the learning rate.
  Default "constant" keeps d fixed.
- --warmup-epochs w: the learning rate rises linearly from 0 over the first w
  epochs, per step, then follows the schedule (both rules).
- --gate-bn full (ng only): BatchNorm's backward for the kept rows divides its
  averages by the full batch size, as the forward did (see local_rule.py).
- --sb-accumulate (bp only): Selective Backprop as published (Jiang et al.
  2019): selected samples wait in a buffer until it holds a full batch, then
  one forward + backward runs on that batch.

Metrics per epoch: train/val loss and accuracy, train time and ms per step,
GPU energy per step (NVML), peak training memory, ReLU activity (fraction of
nonzero activations per layer), MACs per image (dense, and counting only
nonzero inputs), and for "ng" the feedback alignment cos(B, W) per layer.
The best-validation checkpoint is evaluated once on the test set.

--telemetry: also record what happens inside each step (time per phase and
per layer type, update sizes, dead ReLUs, our update vs the true gradient,
B vs W); see telemetry.py. Off by default; training is unchanged except for
the timing synchronization it adds.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .._baseline import EnergyMeter, fingerprint, seed_everything
from ..data import build_loaders
from ..guard import BackpropInvoked, count_autograd_calls, forbid_autograd
from ..timing import peak_memory_mib, reset_peak_memory, synced_time
from .local_rule import LocalRule, supports_coarse_feedback
from .telemetry import Telemetry
from .model import build_vgg8b, dataset_shape

# Per-channel mean / std of the training images (inputs arrive in [0, 1]).
NORM = {
    "MNIST": ((0.1307,), (0.3081,)),
    "FashionMNIST": ((0.2860,), (0.3530,)),
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "CIFAR100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "TinyImageNet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
}


class Prep:
    """GPU-side per-channel normalization and train-time augmentation
    (random crop with 4-pixel zero padding; horizontal flip for RGB only)."""

    def __init__(self, dataset: str, device, augment: bool, seed: int):
        from ..config import canonical_dataset
        name = canonical_dataset(dataset)
        mean, std = NORM[name]
        self.mean = torch.tensor(mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, -1, 1, 1)
        self.augment, self.flip = augment, len(mean) == 3
        self.gen = torch.Generator(device=device).manual_seed(seed + 2)

    def __call__(self, x: torch.Tensor, train: bool) -> torch.Tensor:
        x = (x - self.mean) / self.std
        if not (train and self.augment):
            return x
        n, c, h, w = x.shape
        p = F.pad(x, (4, 4, 4, 4))
        i = torch.randint(0, 9, (n,), device=x.device, generator=self.gen)
        j = torch.randint(0, 9, (n,), device=x.device, generator=self.gen)
        rows = (i[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
        cols = (j[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
        x = p[torch.arange(n, device=x.device)[:, None, None, None],
              torch.arange(c, device=x.device)[None, :, None, None], rows, cols]
        if self.flip:
            f = torch.rand(n, device=x.device, generator=self.gen) < 0.5
            x = torch.where(f[:, None, None, None], x.flip(-1), x)
        return x


def forward_with_relus(net: nn.Sequential, x: torch.Tensor):
    acts = []
    for m in net:
        x = m(x)
        if isinstance(m, nn.ReLU):
            acts.append(x)
    return x, acts


@torch.no_grad()
def evaluate(net: nn.Sequential, loader, prep: Prep, device, max_batches: int = 0) -> dict:
    """Accuracy, loss, per-ReLU activity and MACs per image (dense / nonzero-input)."""
    net.eval()
    n = correct = 0
    loss_sum = 0.0
    relu_nz: list[float] = []
    dense: list[float] = []
    eff: list[float] = []
    for b, (data, targets) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = prep(data.to(device, non_blocking=True), train=False)
        y = targets.to(device, non_blocking=True)
        k = r = 0
        for m in net:
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if isinstance(m, nn.Conv2d):
                    out = m(x)
                    d = out[0].numel() * m.weight[0].numel()       # C_out*H*W x C_in*kh*kw
                else:
                    out = m(x)
                    d = m.weight.numel()
                nz = float((x != 0).float().mean())
                if len(dense) <= k:
                    dense.append(float(d)); eff.append(0.0)
                eff[k] += d * nz * x.shape[0]
                k += 1
                x = out
                continue
            x = m(x)
            if isinstance(m, nn.ReLU):
                if len(relu_nz) <= r:
                    relu_nz.append(0.0)
                relu_nz[r] += float((x != 0).float().mean()) * x.shape[0]
                r += 1
        loss_sum += float(F.cross_entropy(x, y, reduction="sum"))
        correct += int((x.argmax(1) == y).sum())
        n += y.shape[0]
    eff_img = [e / max(n, 1) for e in eff]
    return {"accuracy": correct / max(n, 1), "loss": loss_sum / max(n, 1), "n": n,
            "relu_active": [v / max(n, 1) for v in relu_nz],
            "macs_dense_per_layer": dense, "macs_nonzero_per_layer": eff_img,
            "macs_dense": sum(dense), "macs_nonzero": sum(eff_img),
            # analogue of "network SOPs": every layer after the first (which reads the image)
            "macs_nonzero_network": sum(eff_img[1:])}


@torch.no_grad()
def surprise_select(net: nn.Sequential, x: torch.Tensor, y: torch.Tensor, keep: float) -> torch.Tensor:
    """Indices of the `keep` fraction of samples with the largest |softmax - onehot|,
    from a no-grad train-mode forward that leaves BatchNorm running stats untouched."""
    bns = [m for m in net if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    moms = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0                       # running = (1 - 0) * running + 0 * batch
    logits = net(x)
    for m, mo in zip(bns, moms):
        m.momentum = mo
    err = logits.softmax(1) - F.one_hot(y, logits.shape[1]).to(logits.dtype)
    k = max(1, int(round(keep * x.shape[0])))
    return err.norm(dim=1).topk(k).indices, logits


def decayed_weights(net: nn.Sequential) -> list:
    """The weights Kolen-Pollack decays: every conv/linear weight except the first."""
    ws = [m.weight for m in net if isinstance(m, (nn.Conv2d, nn.Linear))]
    return [w for w in ws[1:] if w.requires_grad]


def build_optimizer(net, args):
    params = [p for p in net.parameters() if p.requires_grad]
    if args.optimizer == "sgd":
        return torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
    if args.optimizer == "adam":
        return torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)
    raise ValueError(args.optimizer)


@torch.no_grad()
def configure_feedback_groups(net, rule, loader, prep, device, mode, seed):
    # Conv2 is before the first pooling layer. Compare post-ReLU channel responses
    # on the same images using only the training split and a separate RNG.
    i = [i for i, m in enumerate(net) if isinstance(m, nn.Conv2d)][1]
    conv = net[i]
    rng = torch.Generator().manual_seed(seed)
    if mode == "random":
        inputs = torch.randperm(conv.in_channels, generator=rng)
        outputs = torch.randperm(conv.out_channels, generator=rng)
    else:
        from torch.utils.data import DataLoader, Subset

        subset = torch.randperm(len(loader.dataset), generator=rng)[:1024].tolist()
        sample = DataLoader(Subset(loader.dataset, subset), batch_size=64, generator=rng)
        earlier, later = [], []
        net.eval()
        try:
            for x, _ in sample:
                x = prep(x.to(device), train=False)
                for j in range(i):
                    x = net[j](x)
                earlier.append(x.mean(dim=(2, 3)).cpu())
                for j in range(i, i + 3):
                    x = net[j](x)
                later.append(x.mean(dim=(2, 3)).cpu())
        finally:
            net.train()
        a, b = torch.cat(earlier), torch.cat(later)
        a = torch.nn.functional.normalize(a - a.mean(0), dim=0)
        b = torch.nn.functional.normalize(b - b.mean(0), dim=0)
        # A spectral partition of cross-layer correlations, with an equal
        # number of channels on each side. The paired vectors share orientation.
        similarity = a.T @ b
        similarity = similarity - similarity.mean(0) - similarity.mean(1, keepdim=True) + similarity.mean()
        u, _, vh = torch.linalg.svd(similarity, full_matrices=False)
        inputs, outputs = u[:, 0].argsort(), vh[0].argsort()
    rule.group_feedback(i, inputs, outputs)


class PlasticityGate:
    """Choose one weight update in each consecutive pair of batches."""

    def __init__(self, module_index, mode):
        from collections import deque

        self.module_index = module_index
        self.mode = mode
        self.scores = deque(maxlen=31)
        self.batches = self.updates = 0
        self.updated_first = False

    def __call__(self, module_index, activations=None, error=None):
        if module_index != self.module_index:
            return True
        if self.mode == "activity-error":
            from statistics import median

            score = float(torch.linalg.vector_norm(activations) * torch.linalg.vector_norm(error))
            above_threshold = not self.scores or score >= median(self.scores)
            self.scores.append(score)
        else:
            above_threshold = True
        if self.batches % 2 == 0:
            self.updated_first = above_threshold
            update = self.updated_first
        else:
            update = not self.updated_first
        self.batches += 1
        self.updates += int(update)
        return update


class FeedbackSendGate:
    """Decide whether to run one feedback convolution, before launching it."""

    def __init__(self, module_index, mode, skip_steps=(), coarse=False):
        from collections import deque

        self.module_index = module_index
        self.mode, self.coarse = mode, coarse
        self.skip_steps = frozenset(skip_steps)
        self.history = deque(maxlen=63)
        self.step = self.skips = self.reduced = 0
        self.last_skipped = False
        self.last_decision = None

    def __call__(self, error):
        rms, threshold = None, None
        reason = self.mode
        skip = self.mode == "matched" and self.step in self.skip_steps
        if self.mode == "adaptive":
            rms = float(torch.linalg.vector_norm(error) / math.sqrt(error.numel()))
            if self.history:
                ordered = sorted(self.history)
                threshold = ordered[(len(ordered) - 1) // 4]
            if not math.isfinite(rms):
                rms, reason = None, "nonfinite"
            else:
                if threshold is None:
                    reason = "initialize"
                elif self.last_skipped:
                    reason = "refresh"
                elif rms < threshold:
                    skip, reason = True, "below_threshold"
                else:
                    reason = "above_threshold"
                self.history.append(rms)
        route = ("coarse" if self.coarse else "skip") if skip else "full"
        self.last_decision = {"module_index": self.module_index, "rms": rms, "threshold": threshold,
                              "sent": route != "skip", "route": route, "reason": reason}
        self.step += 1
        self.skips += int(route == "skip")
        self.reduced += int(route == "coarse")
        self.last_skipped = skip
        return not skip


def run(args) -> dict:
    budget_mode = getattr(args, "credit_update_budget", "off")
    budget_convs = getattr(args, "credit_update_convs", "")
    update_schedule = getattr(args, "credit_update_schedule", "")
    faithful_budget = budget_mode in ("faithful", "faithful-matched")
    if (budget_mode == "faithful-matched") != bool(update_schedule):
        raise ValueError("an update schedule is required only for faithful-matched")
    if budget_convs and budget_mode == "off":
        raise ValueError("--credit-update-convs requires a weight-update budget")
    if budget_mode != "off" and (
        args.arm != "ng" or args.path != "layerwise" or args.feedback != "kolen_pollack"
        or args.trainable != "all" or getattr(args, "gate_keep", 1.0) != 1.0
        or getattr(args, "feedback_groups", "dense") != "dense"
        or getattr(args, "feedback_send", "always") != "always"
        or getattr(args, "trace_feedback_send", False)
        or getattr(args, "plasticity", "dense") != "dense"
        or getattr(args, "resume_warmup", "") or getattr(args, "save_warmup", False)
    ):
        raise ValueError("the credit-budget ablation requires from-scratch KP with full feedback")
    send_mode = getattr(args, "feedback_send", "always")
    coarse = send_mode.endswith("-coarse")
    gate_policy = send_mode.removesuffix("-coarse")
    model_wide = getattr(args, "feedback_send_all", False)
    if model_wide and not coarse:
        raise ValueError("--feedback-send-all requires a coarse feedback mode")
    trace_send = getattr(args, "trace_feedback_send", False)
    probe_feedback = getattr(args, "probe_feedback_counterfactual", False)
    if probe_feedback and (not trace_send or send_mode != "adaptive"
                           or getattr(args, "engine", "rule") != "gametorch"):
        raise ValueError("the feedback probe requires adaptive feedback tracing with gametorch")
    send_schedule = getattr(args, "feedback_send_schedule", "")
    if (gate_policy == "matched") != bool(send_schedule):
        raise ValueError("a skip schedule is required only for --feedback-send matched")
    if trace_send and not getattr(args, "telemetry", False):
        raise ValueError("--trace-feedback-send requires --telemetry")
    if send_mode != "always" or trace_send:
        if (args.arm != "ng" or args.path != "layerwise" or args.feedback != "kolen_pollack"
                or args.trainable != "all" or getattr(args, "gate_keep", 1.0) != 1.0
                or getattr(args, "feedback_groups", "dense") != "dense"
                or getattr(args, "plasticity", "dense") != "dense"
                or getattr(args, "resume_warmup", "") or getattr(args, "save_warmup", False)):
            raise ValueError("feedback sending requires a from-scratch, dense layerwise KP run")
    plasticity = getattr(args, "plasticity", "dense")
    plasticity_after = getattr(args, "plasticity_after", 2)
    resume_warmup = getattr(args, "resume_warmup", "")
    save_warmup = getattr(args, "save_warmup", False)
    if plasticity != "dense" or resume_warmup or save_warmup:
        if (args.feedback != "kolen_pollack" or args.path != "layerwise"
                or args.trainable != "all" or getattr(args, "feedback_groups", "dense") != "dense"
                or getattr(args, "gate_keep", 1.0) != 1.0):
            raise ValueError("the selective-plasticity experiment requires full-batch dense layerwise feedback")
        if args.arm == "bp" and plasticity == "activity-error":
            raise ValueError("the activity-error gate uses the local rule's training signal")
        if save_warmup and (plasticity != "dense" or resume_warmup
                            or not 0 < getattr(args, "stop_epoch", 0) < args.epochs):
            raise ValueError("--save-warmup needs an unbranched dense run stopped before the full schedule")
        if plasticity != "dense" and not 0 <= plasticity_after < min(
            args.epochs, getattr(args, "stop_epoch", 0) or args.epochs
        ):
            raise ValueError("the run must continue past --plasticity-after")
    group_mode = getattr(args, "feedback_groups", "dense")
    group_after = getattr(args, "feedback_group_after", 2)
    if group_mode != "dense" and (
        args.arm != "ng" or args.path != "layerwise" or args.feedback != "kolen_pollack"
        or args.trainable != "all" or not 0 < group_after < min(args.epochs, getattr(args, "stop_epoch", 0) or args.epochs)
    ):
        raise ValueError("grouped feedback requires layerwise KP, all layers, and a completed dense warmup")
    run_dir = Path(args.run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    ch, size, n_out = dataset_shape(args.dataset)
    net = build_vgg8b(ch, size, n_out, width=args.width).to(device)
    if args.trainable == "fc":                          # frozen random conv control
        flat = [i for i, m in enumerate(net) if isinstance(m, nn.Flatten)][0]
        for i, m in enumerate(net):
            if i < flat:
                for p in m.parameters():
                    p.requires_grad_(False)
    gate = None
    if plasticity != "dense":
        conv_indices = [i for i, m in enumerate(net) if isinstance(m, nn.Conv2d)]
        ordinal = getattr(args, "plasticity_conv", 4)
        if not 1 <= ordinal <= len(conv_indices):
            raise ValueError("--plasticity-conv must identify a convolution in this model")
        gate = PlasticityGate(conv_indices[ordinal - 1], plasticity)
    opt = build_optimizer(net, args)
    rule = gt = None
    engine = getattr(args, "engine", "rule")
    if args.arm == "ng":
        kw = dict(path=args.path, feedback=args.feedback, decay=args.kp_decay,
                  mu=args.mu, seed=args.seed + 7919, trainable=args.trainable)
        if getattr(args, "b_init", "random") != "random":
            kw["b_init"] = args.b_init
        if engine == "gametorch":            # the model's own forward + our .backward()
            from ..gametorch import attach
            gt = attach(net, opt, keep=getattr(args, "gate_keep", 1.0),
                        gate_norm=getattr(args, "gate_norm", "kept"),
                        gate_bn=getattr(args, "gate_bn", "kept"), **kw)
            rule = gt.rule
        else:                                # LocalRule's recording forward (same math)
            rule = LocalRule(net, **kw)
    credit_budget = None
    if budget_mode != "off":
        from .credit_budget import CreditUpdateBudget, FaithfulCreditBudget

        convs = [i for i, m in enumerate(net) if isinstance(m, nn.Conv2d)]
        ordinals = [int(x) for x in budget_convs.split(",")] if budget_convs else list(range(1, len(convs) + 1))
        if len(set(ordinals)) != len(ordinals) or any(not 1 <= i <= len(convs) for i in ordinals):
            raise ValueError("--credit-update-convs must specify unique convolution ordinals")
        layers = [convs[i - 1] for i in ordinals
                  if net[convs[i - 1]].padding_mode == "zeros" and not isinstance(net[convs[i - 1]].padding, str)]
        if not layers:
            raise ValueError("no convolutions support the weight-update budget")
        if faithful_budget:
            schedule = None
            if update_schedule:
                raw = json.loads(Path(update_schedule).read_text())
                if not isinstance(raw, dict) or set(raw) != {str(i) for i in layers}:
                    raise ValueError("the update schedule must specify each selected convolution")
                if any(not isinstance(v, list) or any(type(s) is not int or s < 0 for s in v)
                       or len(v) != len(set(v)) for v in raw.values()):
                    raise ValueError("update schedule steps must be unique nonnegative integers")
                schedule = {i: raw[str(i)] for i in layers}
            credit_budget = FaithfulCreditBudget(layers, args.seed + 1837, schedule)
        else:
            credit_budget = CreditUpdateBudget(layers, budget_mode, args.seed + 1837)
        rule.credit_update_budget = credit_budget
        print(f"[credit budget] mode={budget_mode} convolution_ordinals={[convs.index(i)+1 for i in layers]}",
              flush=True)
    loaders = build_loaders(args.dataset, args.data_dir, args.batch_size, args.eval_batch_size,
                            args.val_size, args.seed, num_workers=args.num_workers,
                            pin_memory=device.type == "cuda")
    prep = Prep(args.dataset, device, args.augment, args.seed)
    send_gates = {}
    if send_mode != "always" or trace_send:
        convs = [i for i, m in enumerate(net) if isinstance(m, nn.Conv2d)]
        if model_wide:
            selected = [i for i in convs[1:] if supports_coarse_feedback(net[i])]
        else:
            ordinal = getattr(args, "feedback_send_conv", 2)
            if not 2 <= ordinal <= len(convs):
                raise ValueError("--feedback-send-conv needs a convolution with an earlier layer")
            selected = [convs[ordinal - 1]]
        if not selected or (coarse and not all(supports_coarse_feedback(net[i]) for i in selected)):
            raise ValueError("coarse feedback needs a stride-one, shape-preserving convolution")
        schedules = {}
        if send_schedule:
            raw = json.loads(Path(send_schedule).read_text())
            schedules = raw if model_wide else {str(selected[0]): raw}
            if not isinstance(schedules, dict) or set(schedules) != {str(i) for i in selected}:
                raise ValueError("the schedule must specify each selected convolution")
        batches = min(args.max_train_batches or len(loaders["train"]), len(loaders["train"]))
        epochs = min(getattr(args, "stop_epoch", 0) or args.epochs, args.epochs)
        for i in selected:
            skip_steps = schedules.get(str(i), [])
            if (not isinstance(skip_steps, list)
                    or any(type(s) is not int or not 1 <= s < batches * epochs for s in skip_steps)
                    or len(set(skip_steps)) != len(skip_steps)
                    or any(b - a == 1 for a, b in zip(sorted(skip_steps), sorted(skip_steps)[1:]))):
                raise ValueError("schedule needs unique, nonconsecutive in-range steps after batch one")
            if gate_policy in ("credit", "credit-fixed"):
                from .local_rule import MessageCreditGate
                send_gates[i] = MessageCreditGate(i, convs[convs.index(i)-1], gate_policy == "credit",
                                                 getattr(args, "credit_tolerance", 0.20))
            else:
                send_gates[i] = FeedbackSendGate(i, gate_policy, skip_steps, coarse=coarse)
        rule.feedback_send_gates = send_gates
        print(f"[feedback] policy={send_mode} convolution_ordinals={[convs.index(i)+1 for i in send_gates]}",
              flush=True)
    tel = None
    if getattr(args, "telemetry", False):
        tel = Telemetry(run_dir, net, device, layer_every=args.telemetry_layer_every,
                        grad_every=args.telemetry_grad_every)
        if rule is not None:
            rule.mark = tel.mark
    meter = EnergyMeter(device_index=0)
    n_params = sum(p.numel() for p in net.parameters())
    keep = getattr(args, "gate_keep", 1.0)
    gate_norm = getattr(args, "gate_norm", "kept")
    gate_bn = getattr(args, "gate_bn", "kept")
    warmup = getattr(args, "warmup_epochs", 0.0)
    sb_acc = bool(getattr(args, "sb_accumulate", False))
    if sb_acc and (rule is not None or keep >= 1.0):
        raise ValueError("--sb-accumulate is for the bp arm with --gate-keep < 1")
    steps_per_epoch = args.max_train_batches or len(loaders["train"])
    buf_x = buf_y = None                                # --sb-accumulate buffer
    updates_total = 0
    bp_decay = args.kp_decay if (rule is None and getattr(args, "matched_decay", False)) else 0.0
    base_bp_decay = bp_decay
    decay_ws = decayed_weights(net) if bp_decay else []
    print(f"[cnn] arm={args.arm} path={args.path if rule else '-'} dataset={args.dataset} "
          f"width={args.width} params={n_params:,} opt={args.optimizer} lr={args.lr} "
          f"mu={args.mu} augment={args.augment} trainable={args.trainable} "
          f"gate_keep={keep} gate_norm={gate_norm} gate_bn={gate_bn} warmup_epochs={warmup} "
          f"sb_accumulate={sb_acc} bp_matched_decay={bp_decay} device={device}")

    hist: dict[str, list] = {k: [] for k in (
        "train_loss", "train_acc", "val_loss", "val_acc", "train_time_s", "ms_per_step",
        "train_energy_j", "mj_per_step", "train_peak_mem_mib", "val_relu_active",
        "val_macs_nonzero", "val_macs_nonzero_network", "feedback_alignment", "lr",
        "kept_frac")}
    if gate is not None or save_warmup or resume_warmup:
        hist["plasticity_updates"] = []
    if credit_budget is not None:
        hist["credit_weight_updates"] = []
    if faithful_budget:
        hist["credit_half_masks"], hist["credit_audit_masks"] = [], []
    if model_wide:
        hist["feedback_coarse_masks"] = []
    if send_gates:
        hist["feedback_sent"], hist["feedback_skipped"] = [], []
        hist["feedback_coarse_by_layer"] = []
    best, steps_total, autograd_total = -1.0, 0, 0
    start_epoch = 0
    best_checkpoint = run_dir / "checkpoints" / "best.pt"
    if resume_warmup:
        warmup_path = Path(resume_warmup)
        state = torch.load(warmup_path, map_location="cpu", weights_only=True)
        for key in ("arm", "seed", "dataset", "batch_size", "val_size", "lr", "epochs", "schedule",
                    "engine", "optimizer", "momentum", "wd", "width", "augment", "mu", "kp_decay",
                    "b_init", "decay_schedule", "matched_decay", "warmup_epochs", "max_train_batches"):
            if state["args"][key] != getattr(args, key):
                raise ValueError(f"warmup checkpoint has different {key}")
        start_epoch = state["epoch"]
        if start_epoch >= min(args.epochs, getattr(args, "stop_epoch", 0) or args.epochs):
            raise ValueError("the run must continue past the saved warmup epoch")
        if gate is not None and start_epoch > plasticity_after:
            raise ValueError("the warmup checkpoint ends after the gate was scheduled to activate")
        net.load_state_dict(state["model_state"])
        opt.load_state_dict(state["optimizer_state"])
        if rule is not None:
            rule.B = {i: b.to(device) for i, b in state["rule"]["B"].items()}
            rule.D = {i: d.to(device) for i, d in state["rule"]["D"].items()}
        loaders["train"].generator.set_state(state["loader_rng"])
        prep.gen.set_state(state["prep_rng"])
        hist = state["history"]
        best, steps_total, autograd_total = state["best"], state["steps"], state["autograd_calls"]
        updates_total = state["optimizer_updates"]
        best_checkpoint = warmup_path.with_name("best.pt")
    for epoch in range(start_epoch, args.epochs):
        lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * epoch / args.epochs)) \
            if args.schedule == "cosine" else args.lr
        for g in opt.param_groups:
            g["lr"] = lr
        if getattr(args, "decay_schedule", "constant") == "lr":
            # Decay follows the learning rate: d_t = d * lr_t / lr_0 (both rules).
            f = lr / args.lr
            if rule is not None:
                rule.decay = args.kp_decay * f
            if base_bp_decay:
                bp_decay = base_bp_decay * f
        net.train()
        gate_active = gate is not None and epoch >= plasticity_after
        if rule is not None and gate_active:
            rule.plasticity_gate = gate
        initial_updates = gate.updates if gate_active else 0
        initial_skips = sum(gate.skips for gate in send_gates.values())
        initial_reduced = {i: gate.reduced for i, gate in send_gates.items()}
        coarse_masks, half_masks, audit_masks = [], [], []
        loss_sum = acc_sum = 0.0
        steps = kept = seen = 0
        mem0 = reset_peak_memory(device)
        with meter.measure("train"), count_autograd_calls() as calls:
            t0 = synced_time(device)
            if group_mode != "dense" and epoch == group_after:
                configure_feedback_groups(net, rule, loaders["train"], prep, device, group_mode, args.seed)
                print(f"[cnn] Conv2 feedback groups={group_mode} activated at epoch {epoch + 1}", flush=True)
            for b, (data, targets) in enumerate(loaders["train"]):
                if args.max_train_batches and b >= args.max_train_batches:
                    break
                x = prep(data.to(device, non_blocking=True), train=True)
                y = targets.to(device, non_blocking=True)
                if tel is not None:
                    tel.begin(epoch)
                if credit_budget is not None:
                    credit_budget.begin_step(b, min(steps_per_epoch, len(loaders["train"])))
                    if tel is not None:
                        tel.mark("credit_decision")
                if warmup:
                    g_step = epoch * steps_per_epoch + b
                    w = min(1.0, (g_step + 1) / (warmup * steps_per_epoch))
                    for g in opt.param_groups:
                        g["lr"] = lr * w
                if rule is None and sb_acc:                # Selective Backprop as published
                    sel, full = surprise_select(net, x, y, keep)
                    buf_x = x[sel] if buf_x is None else torch.cat([buf_x, x[sel]])
                    buf_y = y[sel] if buf_y is None else torch.cat([buf_y, y[sel]])
                    if tel is not None:
                        tel.mark("select")
                    if buf_x.shape[0] >= args.batch_size:
                        bx, by = buf_x[:args.batch_size], buf_y[:args.batch_size]
                        buf_x, buf_y = buf_x[args.batch_size:], buf_y[args.batch_size:]
                        logits_b, _ = forward_with_relus(net, bx)
                        loss_b = F.cross_entropy(logits_b, by)
                        if tel is not None:
                            tel.mark("forward")
                        opt.zero_grad(set_to_none=True)
                        loss_b.backward()
                        if tel is not None:
                            tel.mark("backward")
                            tel.grad_stats(loss_b.detach(), by.shape[0])
                        if bp_decay:
                            with torch.no_grad():
                                for w_ in decay_ws:
                                    if w_.requires_grad:
                                        w_.mul_(1.0 - bp_decay)
                        opt.step()
                        updates_total += 1
                        kept += by.shape[0]
                        if tel is not None:
                            tel.mark("optimizer")
                    seen += data.shape[0]
                    logits, lval = full, F.cross_entropy(full, y)
                elif rule is None:
                    if gate_active:
                        layer = net[gate.module_index]
                        update = gate(gate.module_index)
                        for param in layer.parameters():
                            param.requires_grad_(update)
                    full = None
                    if keep < 1.0:                       # Selective Backprop
                        sel, full = surprise_select(net, x, y, keep)
                        y_all = y
                        x, y = x[sel], y[sel]
                        if tel is not None:
                            tel.mark("select")
                    logits, acts = forward_with_relus(net, x)
                    loss = F.cross_entropy(logits, y)
                    if full is not None and gate_norm == "full":   # kept losses / full batch size
                        loss = F.cross_entropy(logits, y, reduction="sum") / y_all.shape[0]
                    obj = loss + args.mu * sum(a.mean() for a in acts) if args.mu else loss
                    if tel is not None:
                        tel.mark("forward")
                        tel.relu_stats([a > 0 for a in acts])
                    opt.zero_grad(set_to_none=True)
                    obj.backward()
                    if tel is not None:
                        tel.mark("backward")
                        tel.grad_stats(loss.detach(), y.shape[0])
                    if bp_decay:                         # same decay KP applies: (1 - d) W_before
                        with torch.no_grad():
                            for w in decay_ws:
                                w.mul_(1.0 - bp_decay)
                    opt.step()
                    updates_total += 1
                    if tel is not None:
                        tel.mark("optimizer")
                    lval, logits = loss.detach(), logits.detach()
                    kept += y.shape[0]
                    seen += data.shape[0]
                    if full is not None:                 # report on the whole batch, as for ng
                        y, logits, lval = y_all, full, F.cross_entropy(full, y_all)
                elif gt is not None:
                    counterfactual = None
                    with forbid_autograd():
                        logits = net(x)                  # the model's own forward
                        loss = gt.cross_entropy(logits, y)
                        if tel is not None:
                            tel.mark("forward")
                            tel.relu_stats(gt.relu_masks(loss))
                        opt.zero_grad(set_to_none=True)
                        if probe_feedback and tel.grad_step():
                            counterfactual = gt.probe_ungated_feedback(loss)
                            tel.mark("feedback_probe")
                        loss.backward()                  # our rule, no autograd
                    if tel is not None:
                        tel.grad_stats(loss.item(), loss.kept)
                        tel.reference(x, y, gt.last_sel, counterfactual)
                        tel.alignment(rule)
                        tel.mark("telemetry")
                    with forbid_autograd():
                        opt.step()                       # + Kolen-Pollack via optimizer hooks
                        if tel is not None:
                            tel.mark("optimizer+kp")
                    lval = loss.detach()
                    kept += loss.kept
                    seen += y.shape[0]
                elif tel is not None:                    # rule.step, split so telemetry can look in
                    with forbid_autograd():
                        logits, saved, activity = rule.forward(x)
                        tel.mark("forward")
                        tel.relu_stats([saved[i] for i in rule.relus])
                        out = rule.compute_grads(logits, saved, y, activity, keep=keep,
                                                 gate_norm=gate_norm, gate_bn=gate_bn)
                        tel.grad_stats(out["loss"], out["kept"])
                    tel.reference(x, y, out["sel"])     # autograd on a copy: measurement only
                    tel.alignment(rule)
                    tel.mark("telemetry")
                    with forbid_autograd():
                        before = rule.snapshot()
                        opt.step()
                        tel.mark("optimizer")
                        rule.after_step(before)
                        tel.mark("kp")
                else:
                    with forbid_autograd():
                        out = rule.step(x, y, opt, keep=keep, gate_norm=gate_norm, gate_bn=gate_bn)
                if rule is not None and gt is None:
                    lval, logits = out["loss"], out["logits"]
                    kept += out["kept"]
                    seen += y.shape[0]
                if tel is not None:
                    if trace_send:
                        tel.feedback_send(send_gates)
                    if credit_budget is not None:
                        tel.credit_updates(credit_budget)
                    tel.end()
                if faithful_budget:
                    route = credit_budget.last_decisions
                    half_masks.append(sum(1 << bit for bit, i in enumerate(credit_budget.layers)
                                          if i in route and not route[i]["full"]))
                    audit_masks.append(sum(1 << bit for bit, i in enumerate(credit_budget.layers)
                                           if i in route and route[i]["audit"]))
                if model_wide:
                    mask = sum(1 << bit for bit, g in enumerate(send_gates.values())
                               if g.last_decision["route"] == "coarse")
                    coarse_masks.append(mask)
                loss_sum += float(lval)
                acc_sum += float((logits.argmax(1) == y).float().mean())
                steps += 1
            train_s = synced_time(device) - t0
        energy = meter.result
        mem = peak_memory_mib(device, mem0)
        ref_calls = 0
        if tel is not None:                            # telemetry's reference calls are not training
            ref_calls = tel.reference_autograd_calls - tel.counted_calls
            tel.counted_calls = tel.reference_autograd_calls
        autograd_total += calls.calls - ref_calls
        if rule is not None and calls.calls - ref_calls:
            raise BackpropInvoked(f"{calls.calls - ref_calls} autograd calls in the local-rule arm")
        steps_total += steps
        val = evaluate(net, loaders["val"], prep, device)
        ej = energy.energy_j if energy is not None else None
        hist["train_loss"].append(loss_sum / max(steps, 1))
        hist["train_acc"].append(acc_sum / max(steps, 1))
        hist["val_loss"].append(val["loss"])
        hist["val_acc"].append(val["accuracy"])
        hist["train_time_s"].append(train_s)
        hist["ms_per_step"].append(1000.0 * train_s / max(steps, 1))
        hist["train_energy_j"].append(ej)
        hist["mj_per_step"].append(None if ej is None else 1000.0 * ej / max(steps, 1))
        hist["train_peak_mem_mib"].append(mem["allocated"])
        hist["val_relu_active"].append(val["relu_active"])
        hist["val_macs_nonzero"].append(val["macs_nonzero"])
        hist["val_macs_nonzero_network"].append(val["macs_nonzero_network"])
        hist["feedback_alignment"].append(rule.alignment() if rule else None)
        hist["lr"].append(lr)
        hist["kept_frac"].append(kept / max(seen, 1))
        if "plasticity_updates" in hist:
            hist["plasticity_updates"].append(gate.updates - initial_updates if gate_active else steps)
        if credit_budget is not None:
            counts = {i: {"full": credit_budget.full_counts[i], "sampled": credit_budget.sampled_counts[i]}
                      for i in credit_budget.layers}
            hist["credit_weight_updates"].append(counts)
            if faithful_budget:
                hist["credit_half_masks"].append(half_masks)
                hist["credit_audit_masks"].append(audit_masks)
            print(f"[credit budget] epoch={epoch + 1} cumulative={counts}", flush=True)
        if send_gates:
            skipped = sum(gate.skips for gate in send_gates.values()) - initial_skips
            reduced = {i: gate.reduced - initial_reduced[i] for i, gate in send_gates.items()}
            sent = steps * len(send_gates) - skipped
            if gate_policy in ("credit", "credit-fixed"):
                (run_dir / "message_credit_audits.json").write_text(json.dumps(
                    {i: g.audits for i, g in send_gates.items()}))
            hist["feedback_sent"].append(sent)
            hist["feedback_skipped"].append(skipped)
            hist["feedback_coarse_by_layer"].append(reduced)
            if model_wide:
                hist["feedback_coarse_masks"].append(coarse_masks)
            print(f"[feedback] epoch={epoch + 1} mode={send_mode} sent={sent} skipped={skipped} "
                  f"coarse={sum(reduced.values())}", flush=True)
        act =sum(val["relu_active"]) / max(len(val["relu_active"]), 1)
        print(f"[epoch {epoch + 1}/{args.epochs}] train_loss={hist['train_loss'][-1]:.4f} "
              f"train_acc={hist['train_acc'][-1]:.4f} val_loss={val['loss']:.4f} "
              f"val_acc={val['accuracy']:.4f} active={act:.3f} "
              f"macs_nz={val['macs_nonzero'] / 1e6:.1f}M lr={lr:.3g} "
              f"step={hist['ms_per_step'][-1]:.1f}ms mem={mem['allocated'] or 0:.0f}MiB", flush=True)
        state = {"model_state": net.state_dict(), "epoch": epoch + 1, "val_accuracy": val["accuracy"],
                 "args": vars(args), "rule": rule.state_dict() if rule else None}
        torch.save(state, run_dir / "checkpoints" / "last.pt")
        if val["accuracy"] > best:
            best = val["accuracy"]
            best_checkpoint = run_dir / "checkpoints" / "best.pt"
            torch.save(state, best_checkpoint)
        if getattr(args, "stop_epoch", 0) and epoch + 1 >= args.stop_epoch:
            break                       # diagnostic: only the first epochs of a longer schedule

    if save_warmup:
        state.update(optimizer_state=opt.state_dict(), loader_rng=loaders["train"].generator.get_state(),
                     prep_rng=prep.gen.get_state(), history=hist, best=best, steps=steps_total,
                     autograd_calls=autograd_total, optimizer_updates=updates_total)
        torch.save(state, run_dir / "checkpoints" / "warmup.pt")

    ckpt = torch.load(best_checkpoint, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state"])
    with meter.measure("test"):
        t0 = synced_time(device)
        test = evaluate(net, loaders["test"], prep, device)
        test_s = synced_time(device) - t0
    tE = meter.result
    meter.shutdown()
    tel_summary = tel.close() if tel is not None else None
    results = {
        "meta": {"arm": args.arm, "path": args.path if rule else None, "dataset": args.dataset,
                 "width": args.width, "params": n_params, "seed": args.seed,
                 "autograd_calls_in_training": autograd_total, "steps": steps_total,
                 "optimizer_updates_bp": updates_total if rule is None else None,
                 "best_epoch": ckpt["epoch"], "fingerprint": fingerprint(),
                 "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
        "args": vars(args),
        "best_val_acc": best,
        "test": {**test, "time_s": test_s,
                 "energy_j": tE.energy_j if tE is not None else None,
                 "mj_per_image": (1000.0 * tE.energy_j / test["n"])
                 if tE is not None and tE.energy_j is not None and test["n"] else None},
        "history": hist,
        "telemetry": tel_summary,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print("RESULT: " + json.dumps({"arm": args.arm, "dataset": args.dataset, "seed": args.seed,
                                   "test_accuracy": test["accuracy"], "best_val_acc": best,
                                   "macs_nonzero_network": test["macs_nonzero_network"],
                                   "autograd_calls": autograd_total}), flush=True)
    return results
