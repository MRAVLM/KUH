#!/usr/bin/env python3
"""Train KUH-SFT: build tokenizer, train the MoE hybrid model, export .kuh.

Usage:
  python3 train/train.py --corpus data/seed.jsonl --out models/kuh-tiny.kuh \
      --merges 1500 --steps 1200 --batch 8 --seq 128 --lr 3e-3

Only numpy is required (see train/requirements.txt).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402
import tokenizer as T  # noqa: E402

ROLE_PREFIX = {"user": "<|user|>", "assistant": "<|assistant|>", "system": "<|system|>"}


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_tokenizer(rows, n_merges):
    texts = []
    for r in rows:
        for m in r["messages"]:
            texts.append(m["text"])
    tok = T.train(texts, n_merges=n_merges)
    return tok


def encode_example(rows, tok, idx):
    """Return (ids, loss_mask) for one conversation."""
    vocab, merges = tok["vocab"], tok["merges"]
    bos, eos = vocab["<|bos|>"], vocab["<|eos|>"]
    ids, mask = [bos], [0]
    for m in rows[idx]["messages"]:
        pre = T.encode(ROLE_PREFIX[m["role"]], vocab, merges)
        ids += pre
        mask += [0] * len(pre)
        body = T.encode(m["text"], vocab, merges) + [eos]
        ids += body
        mask += ([1] if m["role"] == "assistant" else [0]) * len(body)
    return ids, mask


def make_batch(rows, tok, batch, seq, rng):
    B = len(batch)
    ids = np.full((B, seq), tok["vocab"]["<|pad|>"], dtype=np.int64)
    tgt = np.full((B, seq), tok["vocab"]["<|pad|>"], dtype=np.int64)
    msk = np.zeros((B, seq), dtype=np.float32)
    for b, i in enumerate(batch):
        x, m = encode_example(rows, tok, i)
        x = x[: seq + 1]
        if len(x) < 2:
            continue
        inp, tg, mk = x[:-1], x[1:], m[1:]
        L = len(inp)
        ids[b, :L] = inp
        tgt[b, :L] = tg
        msk[b, :L] = mk
    return ids, tgt, msk


def save_kuh(path, cfg, tok, weights):
    tensors = []
    blobs = []
    offset = 0
    for name in sorted(weights.keys()):
        arr = np.ascontiguousarray(weights[name].astype(np.float32))
        raw = arr.tobytes()
        tensors.append({"name": name, "shape": list(arr.shape), "dtype": "f32", "offset": offset, "nbytes": len(raw)})
        blobs.append(raw)
        offset += len(raw)
    header = {"format": "kuh", "version": 1, "config": cfg, "tokenizer": tok, "tensors": tensors}
    hb = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"KUH1")
        f.write(len(hb).to_bytes(4, "little"))
        f.write(hb)
        for raw in blobs:
            f.write(raw)
    return len(hb), offset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/seed.jsonl")
    ap.add_argument("--out", default="models/kuh-tiny.kuh")
    ap.add_argument("--merges", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--ffn-dim", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-rows", type=int, default=64, help="last rows held out from training for eval loss")
    ap.add_argument("--init-from", default=None, help="resume weights from a .kuh file (same cfg)")
    ap.add_argument("--tokenizer-from", default=None, help="reuse tokenizer from a .kuh/.json file")
    ap.add_argument("--grad-check", action="store_true")
    args = ap.parse_args()

    if args.grad_check:
        M.grad_check()
        return

    rng = np.random.default_rng(args.seed)
    rows = load_rows(args.corpus)
    print("corpus: %d conversations" % len(rows))

    if args.tokenizer_from:
        with open(args.tokenizer_from, "rb") as f:
            magic = f.read(4)
            if magic == b"KUH1":
                n = int.from_bytes(f.read(4), "little")
                tok = json.loads(f.read(n).decode("utf-8"))["tokenizer"]
            else:
                f.seek(0)
                tok = json.load(f)
    else:
        t0 = time.time()
        tok = build_tokenizer(rows, args.merges)
        print("tokenizer: vocab=%d merges=%d in %.1fs" % (len(tok["vocab"]), len(tok["merges"]), time.time() - t0))
    V = len(tok["vocab"])
    vocab_size = max(V, max(tok["vocab"].values()) + 1)

    layer_types = ["global" if i % 2 == 0 else "local" for i in range(args.layers)]
    cfg = {
        "vocab_size": vocab_size,
        "dim": args.dim,
        "n_layers": args.layers,
        "n_heads": args.heads,
        "n_kv_heads": args.kv_heads,
        "head_dim": args.dim // args.heads,
        "ffn_dim": args.ffn_dim,
        "n_experts": args.experts,
        "top_k": args.top_k,
        "layer_types": layer_types,
        "window": args.window,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "max_seq": args.seq,
        "name": "KUH",
    }
    total, active = M.param_count(cfg)
    print("config: %s" % json.dumps(cfg))
    print("params: total %.2fM, active/token %.2fM" % (total / 1e6, active / 1e6))

    weights = M.init_weights(cfg, args.seed)
    if args.init_from:
        # resume: load tensors by name
        with open(args.init_from, "rb") as f:
            assert f.read(4) == b"KUH1"
            n = int.from_bytes(f.read(4), "little")
            hdr = json.loads(f.read(n).decode("utf-8"))
            base = f.tell()
            for t in hdr["tensors"]:
                if t["name"] in weights and t["dtype"] == "f32":
                    f.seek(base + t["offset"])
                    arr = np.frombuffer(f.read(t["nbytes"]), dtype="<f4").reshape(t["shape"]).copy()
                    if arr.shape == weights[t["name"]].shape:
                        weights[t["name"]] = arr
        print("resumed from %s" % args.init_from)

    opt = M.Adam(weights, lr=args.lr)
    N = len(rows)
    val_n = max(0, min(args.val_rows, N - 1))
    train_n = N - val_n
    print("split: %d train, %d held-out val" % (train_n, val_n))
    t0 = time.time()
    best = None

    for step in range(1, args.steps + 1):
        batch_idx = rng.integers(0, train_n, size=args.batch)
        ids, tgt, msk = make_batch(rows, tok, batch_idx, args.seq, rng)
        logits, cache = M.forward(weights, cfg, ids)
        loss, dlogits = M.cross_entropy(logits, tgt, msk)
        grads = M.backward(weights, cfg, cache, dlogits)
        gnorm = M.clip_grads(grads, 1.0)
        # warmup 5% then cosine decay
        warm = max(1, args.steps // 20)
        if step <= warm:
            lr = args.lr * step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))
        opt.step(weights, grads, lr=lr)
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            print("step %4d/%d  loss %.4f  lr %.2e  |g| %.2f  %.2fs/step" % (
                step, args.steps, loss, lr, gnorm, el / step), flush=True)
        if args.eval_every and step % args.eval_every == 0:
            # checkpoint before reporting so an interrupted run keeps progress
            save_kuh(args.out, cfg, tok, weights)
            # quick eval on the held-out conversations (never sampled for training)
            ev = np.zeros(3)
            val_idx = np.arange(train_n, train_n + min(val_n, 64))
            if len(val_idx) == 0:
                val_idx = np.arange(min(64, N))
            eids, etgt, emsk = make_batch(rows, tok, val_idx, args.seq, rng)
            elog, _ = M.forward(weights, cfg, eids)
            eloss, _ = M.cross_entropy(elog, etgt, emsk)
            print("  eval loss %.4f  (checkpoint saved)" % eloss, flush=True)

    hb, data = save_kuh(args.out, cfg, tok, weights)
    print("saved %s (header %.1f KB, weights %.2f MB, %.1fs total)" % (args.out, hb / 1024, data / 1e6, time.time() - t0))


if __name__ == "__main__":
    main()
