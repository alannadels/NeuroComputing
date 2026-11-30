"""Byte pair encoding (Sennrich et al. 2016) without external dependencies.

Same conventions as subword-nmt, which the fairseq IWSLT 2014 recipe uses:
merges are learned over word types (with an end-of-word marker), and every
subword that does not end a word carries the "@@" continuation suffix, e.g.

    "unbelievable" -> ["un@@", "believ@@", "able"]

so decoding is " ".join(pieces).replace("@@ ", "").

Learning keeps pair counts up to date incrementally and picks the most frequent
pair from a lazily cleaned max-heap, so 10,000 merges over the IWSLT 2014
training text take on the order of a minute in pure Python.
"""
from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from pathlib import Path

END = "</w>"
CONTINUATION = "@@"


def _merge_word(word: tuple[str, ...], pair: tuple[str, str], merged: str) -> tuple[str, ...]:
    out, i, n = [], 0, len(word)
    while i < n:
        if i < n - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(merged)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def _pairs(word: tuple[str, ...]) -> Counter:
    return Counter(zip(word, word[1:]))


def learn_bpe(word_counts: dict[str, int], num_merges: int) -> list[tuple[str, str]]:
    """Learn up to num_merges merge operations from {word: frequency}."""
    words = [tuple(w[:-1]) + (w[-1] + END,) for w in word_counts]
    freqs = list(word_counts.values())
    stats: Counter = Counter()
    where: dict[tuple[str, str], set[int]] = defaultdict(set)
    for idx, (word, freq) in enumerate(zip(words, freqs)):
        for pair, c in _pairs(word).items():
            stats[pair] += c * freq
            where[pair].add(idx)
    # Max-heap keyed by (count, pair); ties broken by the pair itself so learning is deterministic.
    heap = [(-c, p) for p, c in stats.items()]
    heapq.heapify(heap)

    merges = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        if stats.get(pair, 0) != -neg:
            continue  # stale entry, the count changed after it was pushed
        if -neg < 2:
            break  # nothing left that occurs more than once
        merges.append(pair)
        merged = pair[0] + pair[1]
        changed = set()
        for idx in where.pop(pair, ()):
            old = words[idx]
            if pair not in zip(old, old[1:]):
                continue  # index entry is stale
            new = _merge_word(old, pair, merged)
            freq = freqs[idx]
            for p, c in _pairs(old).items():
                stats[p] -= c * freq
                changed.add(p)
            for p, c in _pairs(new).items():
                stats[p] += c * freq
                where[p].add(idx)
                changed.add(p)
            words[idx] = new
        stats.pop(pair, None)
        for p in changed:
            c = stats.get(p, 0)
            if c <= 0:
                stats.pop(p, None)
            elif p != pair:
                heapq.heappush(heap, (-c, p))
    return merges


class BPE:
    """Applies learned merges to whitespace-tokenized text."""

    def __init__(self, merges: list[tuple[str, str]]):
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.cache: dict[str, list[str]] = {}

    @classmethod
    def learn(cls, sentences: list[list[str]], num_merges: int) -> "BPE":
        return cls(learn_bpe(Counter(t for s in sentences for t in s), num_merges))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(f"{a} {b}\n" for a, b in self.merges), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "BPE":
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls([tuple(line.split(" ")) for line in lines if line])

    def encode_word(self, token: str) -> list[str]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + END,)
        while len(word) > 1:
            best = min(zip(word, word[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            word = _merge_word(word, best, best[0] + best[1])
        pieces = [p + CONTINUATION for p in word[:-1]] + [word[-1][:-len(END)]]
        if pieces[-1] == "":  # the end marker was a piece on its own
            pieces = pieces[:-1]
            pieces[-1] = pieces[-1][:-len(CONTINUATION)]
        self.cache[token] = pieces
        return pieces

    def encode(self, tokens: list[str]) -> list[str]:
        return [p for t in tokens for p in self.encode_word(t)]

    @staticmethod
    def decode(pieces: list[str]) -> str:
        text = " ".join(pieces).replace(CONTINUATION + " ", "")
        return text[:-len(CONTINUATION)] if text.endswith(CONTINUATION) else text
