"""Minimal CIFAR training entry point for the shared-budget rule and standard SGD."""
import argparse
import math

import torch
import torch.nn.functional as F

from neuron_games.data import Prep, build_loaders
from neuron_games.learning import NeuronGames
from neuron_games.model import build_vgg8b


@torch.no_grad()
def accuracy(model, loader, prep, device):
    model.eval()
    correct = 0
    for x, y in loader:
        predictions = model(prep(x.to(device), False)).argmax(1)
        correct += (predictions == y.to(device)).sum()
    return correct.item() / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["cifar10", "cifar100"])
    parser.add_argument("--method", choices=["ng", "bp"], default="ng")
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke", action="store_true", help="Run one update only")
    args = parser.parse_args()
    classes, epochs = (10, 50) if args.dataset == "cifar10" else (100, 200)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("epochs must be positive")
        epochs = args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    model = build_vgg8b(3, 32, classes).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    rule = NeuronGames(model, args.seed) if args.method == "ng" else None
    loaders = build_loaders(args.dataset, args.data, args.seed, args.download, device.type == "cuda")
    prep = Prep(args.dataset, device, True, args.seed)
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = .05 * (1 + math.cos(math.pi * epoch / epochs))
        model.train()
        rows = 0
        for x, y in loaders["train"]:
            x, y = prep(x.to(device), True), y.to(device)
            if rule:
                logits, n = rule.step(opt, x, y)
            else:
                opt.zero_grad(set_to_none=True)
                logits, n = model(x), len(y)
                F.cross_entropy(logits, y).backward()
                opt.step()
            rows += n
            if args.smoke:
                assert logits.shape == (128, classes)
                assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
                print(args.dataset, args.method, device, "finite gradients", n, "update rows")
                return
        val = accuracy(model, loaders["val"], prep, device)
        print(f"Epoch {epoch+1}/{epochs}  validation {val:.2%}  mean rows {rows/len(loaders['train']):.1f}")
    print(f"Final test accuracy {accuracy(model, loaders['test'], prep, device):.2%}")


if __name__ == "__main__":
    main()
