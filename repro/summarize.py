"""Compare step-1 eval logs against S2D-OPD paper Table 1 (Avg@32, %).

Reads the console metrics line `step:0 - val-core/<source>/acc/mean@32:<v> - ...`
from logs/step1_eval_<tag>.log.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = REPO_ROOT / "logs"

# Problem counts, used for the paper's pooled HMMT (63) and Test Avg (93).
N_AIME26, N_NOV, N_FEB = 30, 30, 33

COLS = ["AIME24", "AIME25", "AIME26", "HMMT_NOV", "HMMT_FEB", "HMMT", "TestAvg", "Val24/25"]

# Paper Table 1 (JustRL-1.5B teacher, Qwen3-1.7B student). Val24/25 = mean(AIME24, AIME25).
PAPER = {
    "base": {"AIME24": 49.3, "AIME25": 36.7, "AIME26": 37.7, "HMMT": 28.2, "TestAvg": 31.3, "Val24/25": 43.0},
    "direct": {"AIME24": 59.7, "AIME25": 42.9, "AIME26": 45.4, "HMMT": 32.0, "TestAvg": 36.4, "Val24/25": 51.3},
    "top10": {"AIME24": 61.4, "AIME25": 44.5, "AIME26": 47.4, "HMMT": 32.9, "TestAvg": 37.6, "Val24/25": 52.9},
    # Only the peak validation score is reported for the random-10% control.
    "random10": {"Val24/25": 51.2},
}

# Avg@32 over ~30 problems has a standard error of roughly 1-1.5 points.
TOLERANCE = 3.0


def canonical(source):
    s = re.sub(r"[^a-z0-9]", "", source.lower())
    if "hmmt" in s:
        if "nov" in s:
            return "HMMT_NOV"
        if "feb" in s:
            return "HMMT_FEB"
    for year in ("24", "25", "26"):
        if "aime" in s and (s.endswith(year) or f"20{year}" in s or f"aime{year}" in s):
            return f"AIME{year}"
    return None


def parse_log(path):
    line = None
    for raw in path.read_text(errors="replace").splitlines():
        # The metrics line comes from a Ray actor, so it carries a "(TaskRunner pid=...)" prefix.
        raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        pos = raw.find("step:0 - ")
        if pos >= 0 and "val-core/" in raw:
            line = raw[pos:]
    if line is None:
        return None, {}
    metrics = {}
    for item in line.split(" - ")[1:]:
        key, _, value = item.partition(":")
        # Values are printed as e.g. "np.float64(0.48)".
        value = re.sub(r"^np\.\w+\((.*)\)$", r"\1", value.strip())
        try:
            metrics[key.strip()] = float(value)
        except ValueError:
            pass
    row, raw_keys = {}, {}
    for key, value in metrics.items():
        m = re.fullmatch(r"val-core/(.+)/(acc|reward)/mean@(\d+)", key)
        if not m:
            continue
        col = canonical(m.group(1))
        if col is None or (col in row and m.group(2) != "acc"):
            continue
        row[col] = value * 100
        raw_keys[col] = key
    if "HMMT_NOV" in row and "HMMT_FEB" in row:
        row["HMMT"] = (N_NOV * row["HMMT_NOV"] + N_FEB * row["HMMT_FEB"]) / (N_NOV + N_FEB)
        if "AIME26" in row:
            row["TestAvg"] = (
                N_AIME26 * row["AIME26"] + N_NOV * row["HMMT_NOV"] + N_FEB * row["HMMT_FEB"]
            ) / (N_AIME26 + N_NOV + N_FEB)
    if "AIME24" in row and "AIME25" in row:
        row["Val24/25"] = (row["AIME24"] + row["AIME25"]) / 2
    return raw_keys, row


def fmt(v):
    return f"{v:6.1f}" if v is not None else "     -"


def main():
    tags = sys.argv[1:] or list(PAPER)
    header = f"{'model':<10}{'':<7}" + "".join(f"{c:>10}" for c in COLS)
    print(header)
    print("-" * len(header))
    flagged = []
    for tag in tags:
        log = LOG_ROOT / f"step1_eval_{tag}.log"
        if not log.exists():
            print(f"{tag:<10}(no log: {log})")
            continue
        raw_keys, row = parse_log(log)
        if not row:
            print(f"{tag:<10}(no val-core metrics in {log}; run failed or still running)")
            continue
        paper = PAPER.get(tag, {})
        print(f"{tag:<10}{'ours':<7}" + "".join(f"{fmt(row.get(c)):>10}" for c in COLS))
        print(f"{'':<10}{'paper':<7}" + "".join(f"{fmt(paper.get(c)):>10}" for c in COLS))
        diffs = []
        for c in COLS:
            if c in row and c in paper:
                d = row[c] - paper[c]
                diffs.append(f"{d:+6.1f}")
                if abs(d) > TOLERANCE:
                    flagged.append(f"{tag}/{c}: ours {row[c]:.1f} vs paper {paper[c]:.1f} ({d:+.1f})")
            else:
                diffs.append("     -")
        print(f"{'':<10}{'diff':<7}" + "".join(f"{d:>10}" for d in diffs))
        print(f"{'':<10}sources: " + ", ".join(f"{c}={k}" for c, k in sorted(raw_keys.items())))
    print()
    if flagged:
        print(f"Beyond +/-{TOLERANCE} points:")
        for f in flagged:
            print("  " + f)
    else:
        print(f"All available cells within +/-{TOLERANCE} points of the paper.")


if __name__ == "__main__":
    main()
