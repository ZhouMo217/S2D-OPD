#!/usr/bin/env python3
"""Find the validation-best checkpoint step from a verl training log.

Uses `val-aux/AIME24/reward/mean@32` and `val-aux/AIME25/reward/mean@32`;
score = mean of the two datasets.

Usage:
  python -I repro/find_best_ckpt.py logs/step2_top10.log
"""
import argparse
import re

STEP_RE = re.compile(r"step:(\d+)")
A24_RE = re.compile(r"val-aux/AIME24/reward/mean@32:np\.float64\(([0-9.eE+-]+)\)")
A25_RE = re.compile(r"val-aux/AIME25/reward/mean@32:np\.float64\(([0-9.eE+-]+)\)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--min-step", type=int, default=0)
    args = ap.parse_args()

    best = (-1.0, None, None, None)
    rows = []
    for line in open(args.log, errors="ignore"):
        m24 = A24_RE.search(line)
        m25 = A25_RE.search(line)
        if not (m24 and m25):
            continue
        sm = STEP_RE.search(line)
        step = int(sm.group(1)) if sm else 300  # final metrics line has no step
        if step < args.min_step:
            continue
        a24 = float(m24.group(1)) * 100
        a25 = float(m25.group(1)) * 100
        avg = (a24 + a25) / 2
        rows.append((step, a24, a25, avg))
        if avg > best[0]:
            best = (avg, step, a24, a25)

    print(f"{'step':>5} {'AIME24':>8} {'AIME25':>8} {'avg':>8}")
    for step, a24, a25, avg in rows:
        print(f"{step:>5} {a24:>8.2f} {a25:>8.2f} {avg:>8.2f}")
    print(f"BEST step={best[1]} avg={best[0]:.2f} (AIME24={best[2]:.2f}, AIME25={best[3]:.2f})")


if __name__ == "__main__":
    main()
