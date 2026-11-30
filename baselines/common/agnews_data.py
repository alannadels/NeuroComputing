"""AG News topic classification loader for Transformer encoder training.

AG News (Zhang et al. 2015, "Character-level Convolutional Networks for Text
Classification") has four balanced classes (World, Sports, Business,
Sci/Tech): 120,000 train / 7,600 test news articles. Each CSV row is
(class 1-4, title, description); the model reads title + description. The CSV
files are cached once in <data_dir>/agnews/ (see prefetch_data.py), so offline
GPU jobs can run with download=False.

The dataset has no validation split, so `val_size` training articles are held
out with a seeded permutation. Tokenization is the word-level tokenizer of
common/text_data.py; the vocabulary is built from the remaining training
articles only. Special token ids are shared with the translation loaders:
    <pad>=0, <unk>=1, <bos>=2, <eos>=3

Each batch is a dict:
    tokens    (B, L) long   token ids, right padded, at most max_len per article
    pad_mask  (B, L) bool   True at padding (nn.TransformerEncoder key_padding_mask)
    label     (B,)   long   class id 0..3
    index     (B,)   long   position of the article in its split
"""
from __future__ import annotations

import csv
import io
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common.text_data import PAD_ID, Vocab, tokenize


AGNEWS_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{split}.csv"
AGNEWS_SIZES = {"train": 120000, "test": 7600}
AGNEWS_CLASSES = ("World", "Sports", "Business", "Sci/Tech")


def download_agnews(data_dir: str | Path, download: bool = True) -> Path:
    """Make sure <data_dir>/agnews/{train,test}.csv exist."""
    root = Path(data_dir) / "agnews"
    root.mkdir(parents=True, exist_ok=True)
    for split in AGNEWS_SIZES:
        path = root / f"{split}.csv"
        if path.is_file():
            continue
        if not download:
            raise FileNotFoundError(
                f"{path} not found and download=False; run prefetch_data.py on a node with internet")
        with urllib.request.urlopen(AGNEWS_URL.format(split=split), timeout=60) as resp:
            data = resp.read()
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return root


def read_split(root: Path, split: str) -> list[tuple[str, int]]:
    """Returns (title + description, label 0..3) per article."""
    text = (root / f"{split}.csv").read_text(encoding="utf-8")
    items = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) != 3:
            raise ValueError(f"{split}.csv: expected 3 columns, found {len(row)}: {row[:3]}")
        label = int(row[0]) - 1
        if not 0 <= label < len(AGNEWS_CLASSES):
            raise ValueError(f"{split}.csv: label {row[0]} outside 1..{len(AGNEWS_CLASSES)}")
        # The source escapes line breaks inside descriptions as a literal backslash.
        body = row[2].replace("\\", " ")
        items.append((f"{row[1].strip()} {body.strip()}", label))
    if len(items) != AGNEWS_SIZES[split]:
        raise ValueError(f"{split}: expected {AGNEWS_SIZES[split]} articles, found {len(items)}")
    return items


class ClassificationDataset(Dataset):
    """Pre-tokenized (token ids, label) pairs; raw text kept in `.items`."""

    def __init__(self, items: list[tuple[str, int]], vocab: Vocab, max_len: int | None = None):
        self.items = items
        self.examples = []
        for text, label in items:
            ids = vocab.encode(tokenize(text))[:max_len] or [PAD_ID]
            self.examples.append((torch.tensor(ids, dtype=torch.long), label))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int):
        ids, label = self.examples[i]
        return ids, label, i


def collate_classification(batch) -> dict[str, torch.Tensor]:
    seqs, labels, idx = zip(*batch)
    tokens = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=PAD_ID)
    return {
        "tokens": tokens, "pad_mask": tokens == PAD_ID,
        "label": torch.tensor(labels, dtype=torch.long),
        "index": torch.tensor(idx, dtype=torch.long),
    }


def build_agnews_loaders(
    data_dir: str | Path,
    batch_size: int,
    eval_batch_size: int,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = True,
    download: bool = True,
    val_size: int = 5000,
    min_freq: int = 2,
    max_vocab: int | None = None,
    max_len: int | None = 128,
) -> tuple[dict[str, DataLoader], Vocab]:
    """Returns ({"train", "val", "test"} loaders, vocabulary).

    max_len caps every split (the classifier reads one fixed window per article); 128 tokens keeps
    over 99% of articles whole.
    """
    if not 0 < val_size < AGNEWS_SIZES["train"]:
        raise ValueError(f"val_size must be in 1..{AGNEWS_SIZES['train'] - 1}")
    if max_len is not None and max_len < 1:
        raise ValueError("max_len must be >= 1")
    root = download_agnews(data_dir, download=download)
    full_train = read_split(root, "train")
    test = read_split(root, "test")

    # Held-out validation articles drawn with their own seeded generator, independent of shuffling.
    perm = torch.randperm(len(full_train), generator=torch.Generator().manual_seed(seed)).tolist()
    val = [full_train[i] for i in sorted(perm[:val_size])]
    train = [full_train[i] for i in sorted(perm[val_size:])]

    vocab = Vocab.build([tokenize(t) for t, _ in train], min_freq, max_vocab)
    sets = {split: ClassificationDataset(items, vocab, max_len)
            for split, items in (("train", train), ("val", val), ("test", test))}

    train_gen = torch.Generator().manual_seed(seed + 1)
    common = dict(collate_fn=collate_classification, num_workers=num_workers, pin_memory=pin_memory)
    loaders = {
        "train": DataLoader(sets["train"], batch_size=batch_size, shuffle=True, drop_last=True,
                            generator=train_gen, **common),
        "val": DataLoader(sets["val"], batch_size=eval_batch_size, shuffle=False, drop_last=False, **common),
        "test": DataLoader(sets["test"], batch_size=eval_batch_size, shuffle=False, drop_last=False, **common),
    }
    return loaders, vocab


if __name__ == "__main__":
    import argparse
    from collections import Counter

    from common.text_data import UNK_ID

    ap = argparse.ArgumentParser(description="Download AG News and print loader statistics.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    loaders, vocab = build_agnews_loaders(args.data_dir, batch_size=128, eval_batch_size=256,
                                          seed=20260923, download=not args.no_download, pin_memory=False,
                                          max_len=None)
    print(f"vocab size: {len(vocab)}")
    for split, loader in loaders.items():
        ds = loader.dataset
        lens = sorted(len(t) for t, _ in ds.examples)
        unk = sum(int((t == UNK_ID).sum()) for t, _ in ds.examples) / max(1, sum(lens))
        classes = Counter(label for _, label in ds.examples)
        over = sum(n > 128 for n in lens) / len(lens)
        print(f"{split}: {len(ds)} articles, {len(loader)} batches, mean length {sum(lens) / len(lens):.1f}, "
              f"99th percentile {lens[int(0.99 * len(lens))]}, longer than 128: {over:.2%}, "
              f"unknown-token rate {unk:.2%}, classes {[classes[c] for c in range(len(AGNEWS_CLASSES))]}")
    batch = next(iter(loaders["train"]))
    print({k: tuple(v.shape) for k, v in batch.items()})
    i = int(batch["index"][0])
    print("text:", loaders["train"].dataset.items[i][0])
    print("label:", AGNEWS_CLASSES[int(batch["label"][0])])
