"""WikiText-2 word-level language modeling loader for causal Transformer training.

WikiText-2 (Merity et al. 2016, "Pointer Sentinel Mixture Models") is built
from verified Wikipedia articles: about 2.1 million train / 218 thousand
validation / 246 thousand test tokens. The files used here are the tokenized
copies shipped with the PyTorch word_language_model example (already split on
whitespace, rare words already replaced by <unk>). They are cached once in
<data_dir>/wikitext2/ (see prefetch_data.py), so offline GPU jobs can run with
download=False.

Following the standard setup, every line ends with <eos> and the whole split
is read as one contiguous token stream. The vocabulary is every token of the
training split (the source already did the rare-word replacement, so nothing
is dropped); the source <unk> and <eos> map onto the shared special ids:
    <pad>=0, <unk>=1, <bos>=2, <eos>=3

The stream is cut into non-overlapping blocks of `seq_len` tokens. Training
blocks are shuffled with a seeded generator; validation and test keep every
token, the last short block padded with <pad> in the target (ignore_index).

Each batch is a dict:
    input   (B, L) long   tokens t .. t+L-1
    target  (B, L) long   tokens t+1 .. t+L (next-token labels; ignore_index=PAD_ID)
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from common.text_data import EOS, PAD_ID, UNK, Vocab


WIKITEXT2_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/{name}.txt"
WIKITEXT2_SPLITS = {"train": "train", "val": "valid", "test": "test"}
# Tokens per split including the <eos> added after every line.
WIKITEXT2_SIZES = {"train": 2088628, "val": 217646, "test": 245569}


def download_wikitext2(data_dir: str | Path, download: bool = True) -> Path:
    """Make sure <data_dir>/wikitext2/{train,valid,test}.txt exist."""
    root = Path(data_dir) / "wikitext2"
    root.mkdir(parents=True, exist_ok=True)
    for name in WIKITEXT2_SPLITS.values():
        path = root / f"{name}.txt"
        if path.is_file():
            continue
        if not download:
            raise FileNotFoundError(
                f"{path} not found and download=False; run prefetch_data.py on a node with internet")
        with urllib.request.urlopen(WIKITEXT2_URL.format(name=name), timeout=60) as resp:
            data = resp.read()
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return root


def read_split(root: Path, split: str) -> list[str]:
    """Returns the split as one token list, <eos> after every line."""
    text = (root / f"{WIKITEXT2_SPLITS[split]}.txt").read_text(encoding="utf-8")
    tokens = []
    for line in text.splitlines():
        tokens.extend(line.split())
        tokens.append(EOS)
    if len(tokens) != WIKITEXT2_SIZES[split]:
        raise ValueError(f"{split}: expected {WIKITEXT2_SIZES[split]} tokens, found {len(tokens)}")
    return tokens


class LanguageModelDataset(Dataset):
    """Contiguous token stream cut into blocks of seq_len (input, next-token target) pairs.

    keep_tail keeps the final short block, padded with PAD_ID, so evaluation scores every token.
    """

    def __init__(self, stream: torch.Tensor, seq_len: int, keep_tail: bool = False):
        self.stream, self.seq_len = stream, seq_len
        predicted = stream.numel() - 1  # the first token has no context and is never a target
        self.n_blocks = -(-predicted // seq_len) if keep_tail else predicted // seq_len

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, i: int):
        start = i * self.seq_len
        chunk = self.stream[start:start + self.seq_len + 1]
        inp, tgt = chunk[:-1], chunk[1:]
        if inp.numel() < self.seq_len:
            pad = self.seq_len - inp.numel()
            inp = torch.cat([inp, inp.new_full((pad,), PAD_ID)])
            tgt = torch.cat([tgt, tgt.new_full((pad,), PAD_ID)])
        return inp, tgt


def collate_language_model(batch) -> dict[str, torch.Tensor]:
    inputs, targets = zip(*batch)
    return {"input": torch.stack(inputs), "target": torch.stack(targets)}


def build_wikitext2_loaders(
    data_dir: str | Path,
    batch_size: int,
    eval_batch_size: int,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = True,
    download: bool = True,
    seq_len: int = 128,
) -> tuple[dict[str, DataLoader], Vocab]:
    """Returns ({"train", "val", "test"} loaders, vocabulary)."""
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    root = download_wikitext2(data_dir, download=download)
    tokens = {split: read_split(root, split) for split in WIKITEXT2_SPLITS}

    # min_freq=1: the source already replaced rare words by <unk>, which lands on UNK_ID.
    vocab = Vocab.build([tokens["train"]], min_freq=1)
    assert vocab.stoi[UNK] != PAD_ID and vocab.stoi[EOS] != PAD_ID
    streams = {split: torch.tensor(vocab.encode(t), dtype=torch.long) for split, t in tokens.items()}
    sets = {split: LanguageModelDataset(s, seq_len, keep_tail=split != "train") for split, s in streams.items()}

    train_gen = torch.Generator().manual_seed(seed + 1)
    common = dict(collate_fn=collate_language_model, num_workers=num_workers, pin_memory=pin_memory)
    loaders = {
        "train": DataLoader(sets["train"], batch_size=batch_size, shuffle=True, drop_last=True,
                            generator=train_gen, **common),
        "val": DataLoader(sets["val"], batch_size=eval_batch_size, shuffle=False, drop_last=False, **common),
        "test": DataLoader(sets["test"], batch_size=eval_batch_size, shuffle=False, drop_last=False, **common),
    }
    return loaders, vocab


if __name__ == "__main__":
    import argparse

    from common.text_data import UNK_ID

    ap = argparse.ArgumentParser(description="Download WikiText-2 and print loader statistics.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    loaders, vocab = build_wikitext2_loaders(args.data_dir, batch_size=32, eval_batch_size=64,
                                             seed=20260923, download=not args.no_download, pin_memory=False)
    print(f"vocab size: {len(vocab)}")
    for split, loader in loaders.items():
        ds = loader.dataset
        unk = float((ds.stream == UNK_ID).float().mean())
        targets = sum(int((loader.dataset[i][1] != PAD_ID).sum()) for i in range(len(ds)))
        print(f"{split}: {ds.stream.numel()} tokens, {len(ds)} blocks, {len(loader)} batches, "
              f"{targets} scored targets, unknown-token rate {unk:.2%}")
    batch = next(iter(loaders["train"]))
    print({k: tuple(v.shape) for k, v in batch.items()})
    print("input: ", " ".join(vocab.decode(batch["input"][0][:40], strip_specials=False)))
    print("target:", " ".join(vocab.decode(batch["target"][0][:40], strip_specials=False)))
