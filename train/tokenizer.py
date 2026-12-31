#!/usr/bin/env python3
"""Byte-level BPE tokenizer for KUH.

The tokenizer has no external dependencies and matches the Rust implementation
in crates/kuh-core/src/tokenizer.rs byte for byte:

  * ids 0..7 are special tokens,
  * ids 8..263 are the 256 GPT-2 byte symbols,
  * remaining ids are merges learned on the corpus (rank order).

Vocabulary is saved as JSON: {"specials": [...], "vocab": {symbol: id}, "merges": [[a, b], ...]}
where symbols use the GPT-2 byte-to-unicode table so every byte is printable.
"""
import heapq
import json
from collections import Counter

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|system|>", "<|think|>", "<|endthink|>"]


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


def to_symbols(text):
    return "".join(BYTE_ENCODER[b] for b in text.encode("utf-8"))


def encode(text, vocab, merges, specials=SPECIALS):
    """Encode text to ids. Special token strings are matched literally."""
    rank = {tuple(m): i for i, m in enumerate(merges)}
    cache = {}
    ids = []
    # split so that specials become their own ids
    i = 0
    while i < len(text):
        hit = None
        if text[i] == "<":
            for s in specials:
                if text.startswith(s, i):
                    hit = s
                    break
        if hit is not None:
            ids.append(vocab[hit])
            i += len(hit)
            continue
        j = i
        while j < len(text) and not (text[j] == "<" and any(text.startswith(s, j) for s in specials)):
            j += 1
        syms = list(to_symbols(text[i:j]))
        while len(syms) > 1:
            best = None
            best_rank = None
            for k in range(len(syms) - 1):
                pair = (syms[k], syms[k + 1])
                r = rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best = pair
            if best is None:
                break
            out = []
            k = 0
            while k < len(syms):
                if k + 1 < len(syms) and syms[k] == best[0] and syms[k + 1] == best[1]:
                    out.append(best[0] + best[1])
                    k += 2
                else:
                    out.append(syms[k])
                    k += 1
            syms = out
        for s in syms:
            ids.append(vocab[s])
        i = j
    return ids


def decode(ids, id_to_token):
    out = bytearray()
    for i in ids:
        tok = id_to_token.get(int(i), "")
        if tok in SPECIALS:
            out.extend(tok.encode("utf-8"))
            continue
        for ch in tok:
            b = BYTE_DECODER.get(ch)
            if b is not None:
                out.append(b)
    return out.decode("utf-8", errors="replace")


def train(corpus_texts, n_merges=1500):
    vocab = {}
    for s in SPECIALS:
        vocab[s] = len(vocab)
    for b in range(256):
        vocab[BYTE_ENCODER[b]] = len(vocab)
    merge_list = []
    ranks = {}

    # Word-frequency BPE: chunks keep their leading space, so " word" merges
    # are learned. This is fast enough for a pure-Python trainer.
    freq = Counter()
    for t in corpus_texts:
        if not t:
            continue
        parts = t.split(" ")
        for idx, p in enumerate(parts):
            chunk = (" " if idx > 0 else "") + p
            if chunk:
                freq[chunk] += 1
    words = [(list(to_symbols(w)), c) for w, c in freq.items()]

    def count_pairs(words):
        pc = Counter()
        for w, c in words:
            for k in range(len(w) - 1):
                pc[(w[k], w[k + 1])] += c
        return pc

    pair_counts = count_pairs(words)
    for _ in range(n_merges):
        if not pair_counts:
            break
        best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if pair_counts[best] < 2:
            break
        a, b = best
        new_sym = a + b
        merge_list.append([a, b])
        ranks[(a, b)] = len(merge_list) - 1
        vocab[new_sym] = len(vocab)
        new_words = []
        for w, c in words:
            out = []
            k = 0
            while k < len(w):
                if k + 1 < len(w) and w[k] == a and w[k + 1] == b:
                    out.append(new_sym)
                    k += 2
                else:
                    out.append(w[k])
                    k += 1
            new_words.append((out, c))
        words = new_words
        pair_counts = count_pairs(words)
    return {"specials": SPECIALS, "vocab": vocab, "merges": merge_list}


def save(tok, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tok, f, ensure_ascii=False)


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
