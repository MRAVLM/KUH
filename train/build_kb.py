#!/usr/bin/env python3
"""Build the offline KUH knowledge base from train/facts.py.

Output: knowledge/kuh-facts.jsonl, one document per line:
  {"id": "...", "title": "...", "lang": "fa|en", "text": "...", "source": "kuh-curated"}

Add your own files to knowledge/ (*.jsonl with the same fields, or plain *.txt
files; a .txt file becomes one document titled after its file name).

Usage: python3 train/build_kb.py [--out knowledge/kuh-facts.jsonl]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="knowledge/kuh-facts.jsonl")
    args = ap.parse_args()
    docs = facts.kb_docs()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("wrote %d knowledge documents to %s" % (len(docs), args.out))


if __name__ == "__main__":
    main()
