"""Check the local recurrent derivative and both training paths using real data."""
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F
from data import load
from train import RecurrentLIF, fit


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    net = RecurrentLIF(4, 3, hidden=8).double()
    x = 3 * torch.randn(6, 9, 4, dtype=torch.float64)
    y = torch.arange(6) % 3
    # Cutting the indirect recurrent paths leaves exactly the local eligibility derivative.
    net.feedback.copy_(net.output.weight.detach())
    logits, _, _ = net(x, detach_feedback_paths=True)
    F.cross_entropy(logits, y).backward()
    reference = [p.grad.clone() for p in net.parameters()]
    assert reference[1].abs().sum() > 0
    local_logits = net.local_gradients(x, y)
    torch.testing.assert_close(local_logits, logits)
    for p, grad in zip(net.parameters(), reference):
        torch.testing.assert_close(p.grad, grad)
    print("Local recurrent, input and readout gradients match reference.", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        for ds in ("SHD", "WISDM"):
            splits = load(Path(sys.argv[1]), ds)
            print(ds, "full split sizes", [len(s[2]) for s in splits], flush=True)
            subset = [(x, y, idx[:32]) for x, y, idx in splits]
            for rule in ("bptt", "three_factor"):
                fit(subset, ds, rule, 1, 1, Path(tmp)/ds/rule, "cpu")
            del splits, subset


if __name__ == "__main__":
    main()

