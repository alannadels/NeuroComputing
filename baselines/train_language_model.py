"""Train the decoder-only causal Transformer language model on WikiText-2.

    python train_language_model.py --epochs 30 --no-download

Data: word-level WikiText-2 (PyTorch example copy, <eos> after every line,
vocabulary of every training token), cut into non-overlapping blocks of 128
tokens (see common/wikitext_data.py).

Recipe: Adam (betas 0.9/0.98), linear warmup then inverse square root decay,
gradient clipping 1.0, same schedule as train_translation.py; no label
smoothing by default, so the training loss is directly comparable with the
reported perplexity. The checkpoint with the lowest validation loss is kept,
reloaded, and scored on the test split. Perplexity is exp(mean cross entropy
per target token), every token of validation and test scored once.

Writes results/wikitext2/language_model/<tag>/{config.json, results.json, best.pt}.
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

from common.text_data import PAD_ID
from common.wikitext_data import build_wikitext2_loaders
from models.language_model import TransformerLanguageModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--seq-len", type=int, default=128, help="tokens per block (context length)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max-steps", type=int, default=None, help="stop early after this many steps (smoke tests)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4, help="peak learning rate after warmup")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--no-tie-weights", action="store_true", help="separate output layer instead of the embedding")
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
              max_steps=None, step=0) -> tuple[float, float, int]:
    """One pass; trains when optimizer is given. Returns (loss per target token, token accuracy, step)."""
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, tokens = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            if train and max_steps is not None and step >= max_steps:
                break
            b = to_device(batch, device)
            logits = model(b["input"])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), b["target"].reshape(-1))
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip_grad:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()
                scheduler.step()
                step += 1
            keep = b["target"] != PAD_ID
            n = int(keep.sum())
            loss_sum += loss.item() * n
            correct += int(((logits.argmax(-1) == b["target"]) & keep).sum())
            tokens += n
    return loss_sum / max(1, tokens), correct / max(1, tokens), step


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or f"{time.strftime('%Y%m%d-%H%M%S')}_seed{args.seed}"
    run_dir = Path(args.results_dir) / "wikitext2" / "language_model" / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    loaders, vocab = build_wikitext2_loaders(
        args.data_dir, args.batch_size, args.eval_batch_size, args.seed, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", download=not args.no_download, seq_len=args.seq_len)
    model = TransformerLanguageModel(
        len(vocab), dim=args.dim, heads=args.heads, layers=args.layers, ff_dim=args.ff_dim,
        dropout=args.dropout, max_len=max(512, args.seq_len), tie_weights=not args.no_tie_weights,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())  # tied weights are counted once
    config = {**vars(args), "device": str(device), "n_params": n_params, "vocab": len(vocab),
              "train_tokens": loaders["train"].dataset.stream.numel()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"params={n_params} vocab={len(vocab)} device={device} run_dir={run_dir}", flush=True)

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    warmup = max(1, args.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, math.sqrt(warmup / (s + 1))))

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_epoch, step = float("inf"), 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, step = run_epoch(model, loaders["train"], loss_fn, device, optimizer, scheduler,
                                          args.clip_grad, args.max_steps, step)
        va_loss, va_acc, _ = run_epoch(model, loaders["val"], eval_loss_fn, device)
        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        if va_loss < best_val:
            best_val, best_epoch = va_loss, epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"epoch {epoch:3d} step {step:6d} train loss {tr_loss:.3f} perplexity {math.exp(tr_loss):.1f} | "
              f"val loss {va_loss:.3f} perplexity {math.exp(va_loss):.1f} acc {va_acc:.3f} | "
              f"{time.time() - t0:.0f}s", flush=True)
        if args.max_steps is not None and step >= args.max_steps:
            break
    train_time = time.time() - t0

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    te_loss, te_acc, _ = run_epoch(model, loaders["test"], eval_loss_fn, device)
    results = {
        "best_epoch": best_epoch, "best_val_loss": best_val, "best_val_perplexity": math.exp(best_val),
        "test_loss": te_loss, "test_perplexity": math.exp(te_loss), "test_token_accuracy": te_acc,
        "perplexity_note": f"word level, non-overlapping blocks of {args.seq_len} tokens, every token scored once",
        "train_time_s": train_time, "steps": step, "history": history,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"best epoch {best_epoch} | val perplexity {math.exp(best_val):.1f} | test loss {te_loss:.3f} "
          f"perplexity {math.exp(te_loss):.1f} token accuracy {te_acc:.3f} -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
