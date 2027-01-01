#!/usr/bin/env python3
"""Measure how many curated fact questions the model answers correctly.

Runs the `kuh generate --temperature 0` binary for each sampled question and
checks a loose match against the expected answer.

Usage:
  python3 train/eval_facts.py --model models/kuh-tiny.kuh [--n 30]
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facts as factlib  # noqa: E402

FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def norm(s):
    s = s.lower().translate(FA_DIGITS)
    s = re.sub(r"[^\w\u0600-\u06FF]+", " ", s)
    return " ".join(s.split())


def generate(kuh, model, prompt, max_tokens=48):
    out = subprocess.run(
        [kuh, "generate", "--model", model, "--prompt", prompt, "--max-tokens", str(max_tokens), "--temperature", "0"],
        capture_output=True, text=True, timeout=120,
    )
    return out.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/kuh-tiny.kuh")
    ap.add_argument("--kuh", default="./target/release/kuh")
    ap.add_argument("--n", type=int, default=10, help="questions per language and per arithmetic kind")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # Deterministic sample: every k-th fact, plus arithmetic drills.
    step = max(1, len(factlib.FACTS) // args.n)
    sample = factlib.FACTS[::step][: args.n]
    questions = []
    for f in sample:
        questions.append(("en", f["en"][0], f["en"][1]))
        questions.append(("fa", f["fa"][0], f["fa"][1]))
    drills = factlib.math_drills()
    dstep = max(1, len(drills) // args.n)
    for d in drills[::dstep][: args.n]:
        questions.append(("math-en", d[0], d[1]))
        questions.append(("math-fa", d[2], d[3]))

    buckets = {}
    for kind, q, expected in questions:
        got = generate(args.kuh, args.model, q)
        # A loose check: the key token(s) of the expected answer appear in the output.
        exp_tokens = [t for t in norm(expected).split() if len(t) > 1]
        key = exp_tokens[-1] if exp_tokens else ""
        ok = bool(key) and key in norm(got)
        b = buckets.setdefault(kind, [0, 0])
        b[1] += 1
        b[0] += int(ok)
        if args.verbose:
            print("[%s] %s\n  Q: %s\n  expected: %s\n  got: %s" % (kind, "OK" if ok else "NO", q, expected, got.replace("\n", " ")[:120]))

    total_ok = sum(b[0] for b in buckets.values())
    total_n = sum(b[1] for b in buckets.values())
    print("model: %s" % args.model)
    for kind in sorted(buckets):
        ok, n = buckets[kind]
        print("  %-8s %2d/%2d" % (kind, ok, n))
    print("  total    %2d/%2d (%.0f%%)" % (total_ok, total_n, 100.0 * total_ok / max(1, total_n)))


if __name__ == "__main__":
    main()
