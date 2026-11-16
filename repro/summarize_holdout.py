#!/usr/bin/env python3
"""Summarize verl validation JSONL against one or more eval parquet files.

Generations are grouped by prompt text (validation ordering is interleaved),
then mapped back to the eval parquet item. Prints mean@N, best@N, maj@N per
dataset and overall, plus per-question scores as JSON.

Usage:
  python -I repro/summarize_holdout.py --jsonl outputs/.../0.jsonl \
      --data eval/aime26_clean.parquet eval/hmmt_nov_2025.parquet eval/hmmt_feb_2026.parquet
"""
import argparse
import collections
import json

import pyarrow.parquet as pq


def norm(s):
    return " ".join((s or "").split())


def load_questions(paths):
    items = []
    for path in paths:
        for r in pq.read_table(path).to_pylist():
            content = r["prompt"][0]["content"]
            items.append(
                {
                    "dataset": path.rsplit("/", 1)[-1].replace(".parquet", ""),
                    "index": r.get("extra_info", {}).get("index", ""),
                    "content": content,
                    "gt": str(r.get("reward_model", {}).get("ground_truth", "")),
                }
            )
    return items


def match_question(inp, items):
    for it in items:
        if it["content"] in inp:
            return it
    # fallback: compare without whitespace
    ni = norm(inp)
    for it in items:
        if norm(it["content"]) in ni:
            return it
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    items = load_questions(args.data)
    groups = collections.defaultdict(list)
    unmatched = 0
    for line in open(args.jsonl):
        o = json.loads(line)
        it = match_question(o["input"], items)
        if it is None:
            unmatched += 1
            continue
        groups[(it["dataset"], it["index"])].append(o)

    per = collections.defaultdict(list)
    detail = {}
    for (ds, idx), rows in sorted(groups.items()):
        n = len(rows)
        accs = [1.0 if r.get("acc") else 0.0 for r in rows]
        mean = sum(accs) / n * 100
        best = 1.0 if any(accs) else 0.0
        preds = [str(r.get("pred", "")).strip() for r in rows]
        # A given prediction string is graded deterministically, so reuse `acc`
        # to label each distinct prediction instead of re-implementing the grader.
        pred_ok = {}
        for r in rows:
            p = str(r.get("pred", "")).strip()
            pred_ok.setdefault(p, bool(r.get("acc")))
        vote = collections.Counter(preds).most_common(1)[0][0] if preds else ""
        gt = str(rows[0].get("gts", "")).strip()
        maj = 1.0 if pred_ok.get(vote, False) else 0.0
        per[ds].append((mean, best, maj))
        detail[f"{ds}/{idx}"] = {
            "n": n,
            "mean": round(mean, 2),
            "best": best,
            "maj": maj,
            "vote": vote,
            "gt": gt,
        }

    out = {"unmatched": unmatched, "datasets": {}, "detail": detail}
    print(f"unmatched generations: {unmatched}")
    for ds, vals in per.items():
        m = sum(v[0] for v in vals) / len(vals)
        b = sum(v[1] for v in vals) / len(vals) * 100
        j = sum(v[2] for v in vals) / len(vals) * 100
        out["datasets"][ds] = {
            "nq": len(vals),
            "mean@N": round(m, 2),
            "best@N": round(b, 2),
            "maj@N": round(j, 2),
        }
        print(f"{ds}: nq={len(vals)} mean@N={m:.2f} best@N={b:.2f} maj@N={j:.2f}")
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
