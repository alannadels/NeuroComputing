"""Train the Transformer encoder classifier on AG News.

    python train_classification.py --epochs 10 --no-download

Data: title + description, word-level vocabulary from the training articles
(tokens seen at least twice), at most 128 tokens per article; 5,000 training
articles are held out as the validation split (see common/agnews_data.py).

Recipe: Adam (betas 0.9/0.98), linear warmup then inverse square root decay,
label smoothing 0.1, gradient clipping 1.0, same schedule as
train_translation.py. The checkpoint with the highest validation accuracy is
kept (lower validation loss breaks ties), reloaded, and scored on the test
split.

Writes results/agnews/text_classifier/<tag>/{config.json, results.json, best.pt}.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from common.agnews_data import AGNEWS_CLASSES, build_agnews_loaders
from models.text_classifier import TextClassifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--val-size", type=int, default=5000, help="training articles held out for validation")
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--max-len", type=int, default=128, help="tokens kept per article")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None, help="stop early after this many steps (smoke tests)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4, help="peak learning rate after warmup")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--ff-dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=20260923)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--tag", default=None, help="run folder name (default: timestamp + seed)")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None, clip_grad=None,
              max_steps=None, step=0, num_classes=None) -> tuple[float, float, int, list | None]:
    """One pass; trains when optimizer is given.

    Returns (loss per article, accuracy, step, confusion matrix rows=true columns=predicted or None).
    """
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, seen = 0.0, 0, 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long) if num_classes else None
    with torch.set_grad_enabled(train):
        for batch in loader:
            if train and max_steps is not None and step >= max_steps:
                break
            b = to_device(batch, device)
            logits = model(b["tokens"], b["pad_mask"])
            loss = loss_fn(logits, b["label"])
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip_grad:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()
                scheduler.step()
                step += 1
            pred = logits.argmax(-1)
            n = b["label"].numel()
            loss_sum += loss.item() * n
            correct += int((pred == b["label"]).sum())
            seen += n
            if confusion is not None:
                flat = (b["label"] * num_classes + pred).cpu()
                confusion += torch.bincount(flat, minlength=num_classes ** 2).view(num_classes, num_classes)
    return loss_sum / max(1, seen), correct / max(1, seen), step, (
        confusion.tolist() if confusion is not None else None)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or f"{time.strftime('%Y%m%d-%H%M%S')}_seed{args.seed}"
    run_dir = Path(args.results_dir) / "agnews" / "text_classifier" / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    loaders, vocab = build_agnews_loaders(
        args.data_dir, args.batch_size, args.eval_batch_size, args.seed, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", download=not args.no_download, val_size=args.val_size,
        min_freq=args.min_freq, max_len=args.max_len)
    num_classes = len(AGNEWS_CLASSES)
    model = TextClassifier(
        len(vocab), num_classes, dim=args.dim, heads=args.heads, layers=args.layers, ff_dim=args.ff_dim,
        dropout=args.dropout, max_len=max(512, args.max_len),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    config = {**vars(args), "device": str(device), "n_params": n_params, "vocab": len(vocab),
              "classes": list(AGNEWS_CLASSES)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"params={n_params} vocab={len(vocab)} device={device} run_dir={run_dir}", flush=True)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    warmup = max(1, args.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, math.sqrt(warmup / (s + 1))))

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_key, best_val_loss, best_val_acc, best_epoch, step = None, float("inf"), 0.0, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, step, _ = run_epoch(model, loaders["train"], loss_fn, device, optimizer, scheduler,
                                             args.clip_grad, args.max_steps, step)
        va_loss, va_acc, _, _ = run_epoch(model, loaders["val"], eval_loss_fn, device)
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        key = (va_acc, -va_loss)
        if best_key is None or key > best_key:
            best_key, best_val_acc, best_val_loss, best_epoch = key, va_acc, va_loss, epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"epoch {epoch:3d} step {step:6d} train loss {tr_loss:.3f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.4f} | {time.time() - t0:.0f}s", flush=True)
        if args.max_steps is not None and step >= args.max_steps:
            break
    train_time = time.time() - t0

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    te_loss, te_acc, _, confusion = run_epoch(model, loaders["test"], eval_loss_fn, device,
                                              num_classes=num_classes)
    per_class = {name: row[i] / max(1, sum(row)) for i, (name, row) in enumerate(zip(AGNEWS_CLASSES, confusion))}
    results = {
        "best_epoch": best_epoch, "best_val_accuracy": best_val_acc, "best_val_loss": best_val_loss,
        "test_loss": te_loss, "test_accuracy": te_acc, "test_error": 1 - te_acc,
        "test_per_class_accuracy": per_class, "test_confusion_matrix": confusion,
        "confusion_note": "rows are true classes, columns are predicted classes, order " + ", ".join(AGNEWS_CLASSES),
        "train_time_s": train_time, "steps": step, "history": history,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"best epoch {best_epoch} | test loss {te_loss:.3f} accuracy {te_acc:.4f} -> {run_dir}", flush=True)
    print("  per class accuracy: " + ", ".join(f"{k} {v:.4f}" for k, v in per_class.items()))


if __name__ == "__main__":
    main()
