# body_client/benchmark/analyze_latency.py
#
# Reads one or more latency CSVs and prints, per stage:
#   n, median, p95, p99, max   (milliseconds)
# No means: a mean blends the tail into the middle, and the tail is the finding.
#
# Rows are split into groups that should not be pooled:
#   - path: wav vs live (different stages exist)
#   - question 1 vs questions 2+ (q1 skips the history-condensing LLM call)
# Stage statistics use successful rows only; failed rows are counted and
# listed separately so they can't pass for fast successes.
#
#   vashuo\Scripts\python.exe body_client\benchmark\analyze_latency.py latency_wav.csv [latency_live.csv ...]

import collections
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from latency_log import COLUMNS

STAGES = [c for c in COLUMNS if c.endswith("_ms")]


def load(paths):
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def report(label, rows):
    ok = [r for r in rows if r["ok"] == "True"]
    failed = [r for r in rows if r["ok"] != "True"]
    retried = [r for r in ok if r["attempts"] not in ("", "1")]

    print(f"\n=== {label} ===")
    print(f"rows {len(rows)}   ok {len(ok)}   failed {len(failed)}   "
          f"ok-but-retried {len(retried)}")

    # q2+ rows whose server history was actually empty (e.g. q1 failed, so
    # nothing was appended) did NOT do the condensing call -- flag them.
    if label.endswith("q2+"):
        empty = sum(1 for r in rows if r["history_turns"] == "0")
        if empty:
            print(f"WARNING: {empty} q2+ rows had history_turns=0 (no condensing call)")

    print(f"{'stage':32} {'n':>4} {'median':>9} {'p95':>9} {'p99':>9} {'max':>9}")
    for stage in STAGES:
        values = [float(r[stage]) for r in ok if r[stage] != ""]
        if not values:
            continue
        p50, p95, p99 = np.percentile(values, [50, 95, 99])  # linear interpolation
        print(f"{stage:32} {len(values):>4} {p50:>9.0f} {p95:>9.0f} {p99:>9.0f} {max(values):>9.0f}")

    if failed:
        print("failures:")
        reasons = collections.Counter(r["error"][:90] or "(no error text)" for r in failed)
        for reason, count in reasons.most_common():
            print(f"  {count:3d} x {reason}")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: analyze_latency.py file.csv [more.csv ...]")
    rows = load(sys.argv[1:])

    groups = collections.defaultdict(list)
    for r in rows:
        which = "q1" if r["question_index"] == "1" else "q2+"
        groups[(r["path"], which)].append(r)

    for (path, which), group in sorted(groups.items()):
        report(f"{path} {which}", group)

    print("\nNote: with n < 100, p99 is interpolated between the top two values "
          "and is close to max; treat it as 'the worst case seen', not a true p99.")


if __name__ == "__main__":
    main()
