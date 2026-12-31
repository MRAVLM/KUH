#!/usr/bin/env python3
"""Reference inference in numpy (used to validate the Rust engine).

Usage: python3 train/infer.py models/kuh-tiny.kuh "Who are you?" [--temp 0.0] [--max 64]
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import model as M  # noqa: E402
import tokenizer as T  # noqa: E402


def load_kuh(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"KUH1"
        n = int.from_bytes(f.read(4), "little")
        hdr = json.loads(f.read(n).decode("utf-8"))
        base = f.tell()
        w = {}
        for t in hdr["tensors"]:
            f.seek(base + t["offset"])
            raw = f.read(t["nbytes"])
            arr = np.frombuffer(raw, dtype="<f4").reshape(t["shape"]).copy()
            w[t["name"]] = arr
    return hdr["config"], hdr["tokenizer"], w


def build_prompt(tok, messages):
    v, m = tok["vocab"], tok["merges"]
    ids = [v["<|bos|>"]]
    for role, text in messages:
        ids.append(v["<|%s|>" % role])
        ids += T.encode(text, v, m)
        ids.append(v["<|eos|>"])
    ids.append(v["<|assistant|>"])
    return ids


def generate(w, cfg, ids, max_new=64, temp=0.0, top_k=40, top_p=0.9, seed=42):
    out = []
    cur = list(ids)
    rng = np.random.default_rng(seed)
    cache = None
    for step in range(max_new):
        if len(cur) > cfg["max_seq"]:
            break
        logits, cache = M.forward(w, cfg, np.array([cur], dtype=np.int64))
        l = logits[0, -1].astype(np.float64)
        if temp <= 0:
            nxt = int(np.argmax(l))
        else:
            l = l / temp
            order = np.argsort(-l, kind="stable")[:top_k]
            z = l[order]
            z = z - z.max()
            p = np.exp(z) / np.exp(z).sum()
            keep = 0
            cum = 0.0
            for i, q in enumerate(p):
                cum += q
                keep = i + 1
                if cum >= top_p:
                    break
            p = p[:keep] / p[:keep].sum()
            nxt = int(order[rng.choice(len(p), p=p)])
        if nxt == w and False:
            break
        eos = None
        if nxt == eos:
            break
        if nxt == cfg["_eos"]:
            break
        out.append(nxt)
        cur.append(nxt)
        if nxt == cfg["_eos"]:
            break
    return out


def main():
    path = sys.argv[1]
    prompt = sys.argv[2]
    cfg, tok, w = load_kuh(path)
    cfg["_eos"] = tok["vocab"]["<|eos|>"]
    ids = build_prompt(tok, [("user", prompt)])
    out = generate(w, cfg, ids, max_new=64, temp=0.0)
    id_to_token = {v: k for k, v in tok["vocab"].items()}
    print("prompt ids:", ids)
    print("output:", repr(T.decode(out, id_to_token)))


if __name__ == "__main__":
    main()
