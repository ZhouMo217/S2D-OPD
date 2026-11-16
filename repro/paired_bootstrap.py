#!/usr/bin/env python3
"""Question-level paired bootstrap for two validation JSONLs.

Usage:
  python -I repro/paired_bootstrap.py A.jsonl B.jsonl \
      --data eval/aime26.parquet [--n-boot 10000]

Prints mean@N for A and B, paired difference (A-B), paired SE, and the
percentile 95% CI over questions.
"""
import argparse
import collections
import json
import random

import pyarrow.parquet as pq


def norm(s):
    return " ".join((s or "").split())


def load_items(paths):
    items = []
    for path in paths:
        for r in pq.read_table(path).to_pylist():
            items.append(
                {
                    "dataset": path.rsplit("/", 1)[-1].replace(".parquet", ""),
                    "index": r.get("extra_info", {}).get("index", ""),
                    "content": r["prompt"][0]["content"],
                }
            )
    return items


def match(inp, items):
    for it in items:
        if it["content"] in inp:
            return (it["dataset"], it["index"])
    ni = norm(inp)
    for it in items:
        if norm(it["content"]) in ni:
            return (it["dataset"], it["index"])
    return None


def scores(path, items):
    groups = collections.defaultdict(list)
    for line in open(path):
        o = json.loads(line)
        key = match(o["input"], items)
        if key is not None:
            groups[key].append(1.0 if o.get("acc") else 0.0)
    return {k: sum(v) / len(v) for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    items = load_items(args.data)
    a = scores(args.a, items)
    b = scores(args.b, items)
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    n = len(diffs)
    mean_a = sum(a[k] for k in keys) / n * 100
    mean_b = sum(b[k] for k in keys) / n * 100
    mean_d = sum(diffs) / n * 100
    var = sum((d - sum(diffs) / n) ** 2 for d in diffs) / (n - 1)
    se = (var / n) ** 0.5 * 100

    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n * 100
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * args.n_boot)]
    hi = boots[int(0.975 * args.n_boot) - 1]

    print(f"questions: {n}")
    print(f"A mean@N: {mean_a:.2f}")
    print(f"B mean@N: {mean_b:.2f}")
    print(f"paired diff (A-B): {mean_d:+.2f} pp, SE {se:.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
