"""Independent recurrent LIF comparison. Run queue.py for paired full runs."""
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class RecurrentLIF(nn.Module):
    def __init__(self, inputs, classes, hidden=128):
        super().__init__()
        self.input = nn.Linear(inputs, hidden, bias=False)
        self.recurrent = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, classes, bias=False)
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.orthogonal_(self.recurrent.weight, gain=0.5)
        self.register_buffer("feedback", torch.randn(classes, hidden) / math.sqrt(hidden))
        self.decay = math.exp(-0.1)

    def forward(self, x, record=False, detach_feedback_paths=False, surrogate_gain=1.0, record_voltage=False):
        drive = self.input(x)
        voltage = drive.new_zeros(drive.shape[0], drive.shape[2])
        spike = torch.zeros_like(voltage)
        count = torch.zeros_like(voltage)
        history = []
        for current in drive.unbind(1):
            previous = spike.detach() if detach_feedback_paths else spike
            voltage = self.decay * voltage + current + self.recurrent(previous) - spike.detach()
            z = voltage - 1
            hard = (z >= 0).to(z.dtype)
            if record_voltage:
                history.append((previous, z, hard))
            elif record:
                history.append((previous, (1 + z.abs()).reciprocal().square()))
            if torch.is_grad_enabled():
                soft = z / (1 + z.abs())
                spike = hard + surrogate_gain * (soft - soft.detach())
            else:
                spike = hard
            count = count + spike
        features = count / math.sqrt(x.size(1))
        return self.output(features), features, history

    @torch.no_grad()
    def local_gradients(self, x, y):
        logits, features, history = self(x, record=True)
        error = (logits.softmax(1) - F.one_hot(y, logits.size(1))) / len(y)
        self.output.weight.grad = error.T @ features
        signal = (error @ self.feedback) / math.sqrt(x.size(1))
        pre_input = torch.zeros_like(x[:, 0])
        pre_recurrent = torch.zeros_like(features)
        input_grad = torch.zeros_like(self.input.weight)
        recurrent_grad = torch.zeros_like(self.recurrent.weight)
        for current, (previous, slope) in zip(x.unbind(1), history):
            pre_input.mul_(self.decay).add_(current)
            pre_recurrent.mul_(self.decay).add_(previous)
            modulated = (signal * slope).T
            input_grad.addmm_(modulated, pre_input)
            recurrent_grad.addmm_(modulated, pre_recurrent)
        self.input.weight.grad = input_grad
        self.recurrent.weight.grad = recurrent_grad
        return logits


@torch.no_grad()
def evaluate(model, split, device):
    x, y, idx = split
    hits = 0
    for batch in idx.split(128):
        logits, _, _ = model(x[batch].to(device, torch.float32))
        hits += (logits.argmax(1).cpu() == y[batch]).sum().item()
    return hits / len(idx)


def fit(splits, dataset, rule, seed, epochs, dest, device, energy=None, checkpoint_epochs=()):
    dest.mkdir(parents=True, exist_ok=False)
    x, y, train_idx = splits[0]
    torch.manual_seed(seed)
    model = RecurrentLIF(x.size(-1), 20 if dataset == "SHD" else 18).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed + 1)
    history = []
    best = -1
    config = dict(dataset=dataset, rule=rule, seed=seed, epochs=epochs, batch_size=128,
                  hidden=128, optimizer="Adam", lr=0.001, split_sizes=[len(s[2]) for s in splits],
                  device=str(device), decay=model.decay, threshold=1, torch_version=str(torch.__version__),
                  checkpoint_epochs=list(checkpoint_epochs),
                  energy_method=getattr(energy, "method", None),
                  energy_sample_hz=getattr(energy, "sample_hz", None))
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    start = energy() if energy else None
    start_time = time.perf_counter()
    budget_results = {}
    for epoch in range(1, epochs + 1):
        hits = 0
        order = train_idx[torch.randperm(len(train_idx), generator=generator)]
        for batch in order.split(128):
            xb, yb = x[batch].to(device, torch.float32), y[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            if rule == "bptt":
                logits, _, _ = model(xb)
                F.cross_entropy(logits, yb).backward()
            else:
                logits = model.local_gradients(xb, yb)
            optimizer.step()
            hits += (logits.detach().argmax(1) == yb).sum().item()
        val = evaluate(model, splits[1], device)
        if val > best:
            best, best_epoch = val, epoch
            torch.save(model.state_dict(), dest / "best.pt")
        row = dict(epoch=epoch, train_acc=hits / len(order), val_acc=val,
                   cumulative_train_val_j=energy()-start if energy else None,
                   cumulative_train_val_s=time.perf_counter()-start_time)
        if epoch in checkpoint_epochs:
            shutil.copyfile(dest / "best.pt", dest / f"best-through-{epoch}.pt")
            budget_results[epoch] = dict(best_epoch=best_epoch, best_val=best,
                                        train_val_j=row["cumulative_train_val_j"],
                                        train_val_s=row["cumulative_train_val_s"])
        history.append(row)
        with (dest / "epochs.jsonl").open("a") as log:
            print(json.dumps(row), file=log)
        print(dataset, rule, seed, row, flush=True)
    model.load_state_dict(torch.load(dest / "best.pt", weights_only=True, map_location=device))
    begin_test = energy() if energy else None
    test = evaluate(model, splits[2], device)
    result = dict(best_epoch=best_epoch, best_val=best, test=test,
                  train_val_j=history[-1]["cumulative_train_val_j"],
                  test_j=energy()-begin_test if energy else None,
                  train_val_s=history[-1]["cumulative_train_val_s"])
    for budget, budget_result in budget_results.items():
        model.load_state_dict(torch.load(dest / f"best-through-{budget}.pt",
                                         weights_only=True, map_location=device))
        budget_result["test"] = evaluate(model, splits[2], device)
        (dest / f"results-through-{budget}.json").write_text(json.dumps(budget_result, indent=2))
    (dest / "results.json").write_text(json.dumps(result, indent=2))

