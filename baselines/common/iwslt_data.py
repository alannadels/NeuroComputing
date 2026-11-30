"""IWSLT 2014 German-English translation loader (fairseq preprocessing, byte pair encoding).

IWSLT 2014 pairs TED talk transcripts in German and English. The split used
here is the standard fairseq one (examples/translation/prepare-iwslt14.sh):
160,239 train / 7,283 validation / 6,750 test sentence pairs. The text is
already lowercased and Moses-tokenized, so it is split on whitespace. Moses
escapes such as `&apos;` and `&quot;` are kept as tokens, as in fairseq.

Byte pair encoding follows the same recipe: one joint German+English model with
10,000 merges learned on the training split (common/bpe.py, subword-nmt
conventions), then one vocabulary per language. The merges are cached in
<data_dir>/iwslt14/bpe<merges>.codes, so they are learned only once.

The preprocessed files come from a Hugging Face mirror of the fairseq output
(one zip, about 13 MB) and are cached in <data_dir>/iwslt14/de-en/ by
prefetch_data.py, so offline GPU jobs can run with download=False.

Batches have the same layout as Multi30k (see common/text_data.py). BLEU is
scored on word-level text after the subword markers are removed: use
`dataset.decode_target(ids)` for hypotheses and `dataset.references()` for
references, with sacrebleu tokenize="none". This is tokenized, lowercased BLEU,
the number fairseq reports for this setup.
"""
from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from common.bpe import BPE
from common.text_data import UNK_ID, TranslationDataset, Vocab, collate_translation

IWSLT14_URL = ("https://huggingface.co/datasets/bbaaaa/iwslt14-de-en-preprocess/"
               "resolve/main/data/de-en.zip")
IWSLT14_SPLITS = {"train": "train", "val": "valid", "test": "test"}
IWSLT14_SIZES = {"train": 160239, "val": 7283, "test": 6750}
IWSLT14_LANGS = ("de", "en")


def download_iwslt14(data_dir: str | Path, download: bool = True) -> Path:
    """Make sure <data_dir>/iwslt14/de-en/{train,valid,test}.{de,en} exist."""
    base = Path(data_dir) / "iwslt14"
    root = base / "de-en"
    wanted = [f"{name}.{lang}" for name in IWSLT14_SPLITS.values() for lang in IWSLT14_LANGS]
    if all((root / f).is_file() for f in wanted):
        return root
    if not download:
        raise FileNotFoundError(
            f"{root} is incomplete and download=False; run prefetch_data.py on a node with internet")
    root.mkdir(parents=True, exist_ok=True)
    archive = base / "de-en.zip.tmp"
    with urllib.request.urlopen(IWSLT14_URL, timeout=120) as resp, open(archive, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    try:
        with zipfile.ZipFile(archive) as zf:
            names = set(zf.namelist())
            for f in wanted:
                member = f"de-en/{f}"  # read only the expected members, never extract the whole archive
                if member not in names:
                    raise ValueError(f"{IWSLT14_URL} has no member {member}")
                tmp = root / f"{f}.tmp"
                tmp.write_bytes(zf.read(member))
                tmp.replace(root / f)
    finally:
        os.remove(archive)
    return root


def read_split(root: Path, split: str, src_lang: str, tgt_lang: str) -> list[tuple[str, str]]:
    name = IWSLT14_SPLITS[split]
    src = (root / f"{name}.{src_lang}").read_text(encoding="utf-8").splitlines()
    tgt = (root / f"{name}.{tgt_lang}").read_text(encoding="utf-8").splitlines()
    if len(src) != len(tgt):
        raise ValueError(f"{split}: {len(src)} {src_lang} lines but {len(tgt)} {tgt_lang} lines")
    if len(src) != IWSLT14_SIZES[split]:
        raise ValueError(f"{split}: expected {IWSLT14_SIZES[split]} pairs, found {len(src)}")
    return [(s.strip(), t.strip()) for s, t in zip(src, tgt)]


class BPETokenizer:
    """Whitespace split followed by byte pair encoding (a class, not a lambda, so workers can pickle it)."""

    def __init__(self, bpe: BPE):
        self.bpe = bpe

    def __call__(self, text: str) -> list[str]:
        return self.bpe.encode(text.split())


def load_or_learn_bpe(base: Path, train_pairs: list[tuple[str, str]], merges: int) -> BPE:
    """Joint German+English merges learned on the training split, cached next to the data."""
    path = base / f"bpe{merges}.codes"
    if path.is_file():
        return BPE.load(path)
    sentences = [s.split() for pair in train_pairs for s in pair]
    bpe = BPE.learn(sentences, merges)
    bpe.save(path)
    return bpe


def build_iwslt14_loaders(
    data_dir: str | Path,
    batch_size: int,
    eval_batch_size: int,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = True,
    download: bool = True,
    src_lang: str = "de",
    tgt_lang: str = "en",
    bpe_merges: int = 10000,
    min_freq: int = 1,
    max_vocab: int | None = None,
    max_len: int | None = None,
) -> tuple[dict[str, DataLoader], dict[str, Vocab]]:
    """Returns ({"train", "val", "test"} loaders, {"src", "tgt"} vocabularies).

    German -> English by default, the usual IWSLT 2014 direction. Every subword
    seen in training is kept (min_freq=1), as fairseq does. max_len, when set,
    caps training sequence length in subwords including <bos>/<eos>.
    """
    if {src_lang, tgt_lang} != set(IWSLT14_LANGS):
        raise ValueError(f"src_lang/tgt_lang must be one each of {IWSLT14_LANGS}")
    if max_len is not None and max_len < 2:
        raise ValueError("max_len must be >= 2 (room for <bos>/<eos> plus one token)")
    root = download_iwslt14(data_dir, download=download)
    pairs = {split: read_split(root, split, src_lang, tgt_lang) for split in IWSLT14_SPLITS}

    tokenizer = BPETokenizer(load_or_learn_bpe(root.parent, pairs["train"], bpe_merges))
    train_src = [tokenizer(s) for s, _ in pairs["train"]]
    train_tgt = [tokenizer(t) for _, t in pairs["train"]]
    vocabs = {"src": Vocab.build(train_src, min_freq, max_vocab),
              "tgt": Vocab.build(train_tgt, min_freq, max_vocab)}
    sets = {split: TranslationDataset(p, vocabs["src"], vocabs["tgt"], max_len if split == "train" else None,
                                      tokenizer=tokenizer, detokenize=BPE.decode)
            for split, p in pairs.items()}

    train_gen = torch.Generator().manual_seed(seed + 1)
    common = dict(collate_fn=collate_translation, num_workers=num_workers, pin_memory=pin_memory)
    loaders = {
        "train": DataLoader(sets["train"], batch_size=batch_size, shuffle=True, drop_last=True,
                            generator=train_gen, **common),
        "val": DataLoader(sets["val"], batch_size=eval_batch_size, shuffle=False, drop_last=False, **common),
        "test": DataLoader(sets["test"], batch_size=eval_batch_size, shuffle=False, drop_last=False, **common),
    }
    return loaders, vocabs


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download IWSLT 2014 German-English and print loader statistics.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    loaders, vocabs = build_iwslt14_loaders(args.data_dir, batch_size=128, eval_batch_size=256,
                                            seed=20260923, download=not args.no_download, pin_memory=False)
    print(f"vocab sizes: src={len(vocabs['src'])} tgt={len(vocabs['tgt'])}")
    for split, loader in loaders.items():
        ds = loader.dataset
        lens = [len(t) for _, t in ds.examples]
        unk = sum(int((t == UNK_ID).sum()) for _, t in ds.examples) / max(1, sum(lens))
        print(f"{split}: {len(ds)} pairs, {len(loader)} batches, mean target length "
              f"{sum(lens) / len(lens):.1f} subwords (max {max(lens)}), target unknown-token rate {unk:.2%}")
    test = loaders["test"].dataset
    raw, refs = [t for _, t in test.pairs], test.references()
    print(f"test references equal raw text after removing subword markers: "
          f"{sum(a == b for a, b in zip(raw, refs))}/{len(raw)}")
    batch = next(iter(loaders["train"]))
    print({k: tuple(v.shape) for k, v in batch.items()})
    i = int(batch["index"][0])
    print("source:", loaders["train"].dataset.pairs[i][0])
    print("decoded target:", loaders["train"].dataset.decode_target(batch["tgt_out"][0]))
