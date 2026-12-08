# body_client/benchmark/analyze_by_question.py
#
# analyze_latency.py groups rows two ways: q1 vs q2+. That hides the thing
# we now need to see.
#
# prompts.txt is:
#   1. What is autism?                                     (history empty)
#   2. What are some strengths people with ADHD have?      (standalone)
#   3. What can a manager do to support that at work?      (real follow-up: "that")
#   4. What is dyslexia?                                   (standalone)
#   5. How can a teacher help a student with dyslexia?     (standalone)
#
# Only q3 actually needs rewriting. The condensing prompt says to return the
# question unchanged otherwise, so q2/q4/q5 should cost close to nothing
# extra. If they don't, the condensing call is expensive no matter what it
# is asked to do -- which is the open question.
#
#   vashuo\Scripts\python.exe body_client\benchmark\analyze_by_question.py latency_wav.csv

import collections
import csv
import sys

import numpy as np

PROMPTS = {
    "1": "q1  autism            (history empty)",
    "2": "q2  ADHD strengths    (standalone)",
    "3": "q3  manager/'that'    (real follow-up)",
    "4": "q4  dyslexia          (standalone)",
    "5": "q5  teacher help      (standalone)",
}


def load(paths):
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def stat(rows, column):
    values = [float(r[column]) for r in rows if r.get(column) not in ("", None)]
    if not values:
        return None
    return len(values), np.percentile(values, 50), np.percentile(values, 95)


def table(title, rows, key, labels=None):
    print(f"\n=== {title} ===")
    print(f"{'group':40} {'n':>4} {'retr+gen p50':>13} {'p95':>9} {'transcribe p50':>15}")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)

    baseline = None
    for value in sorted(groups, key=lambda v: (len(v), v)):
        ok = [r for r in groups[value] if r["ok"] == "True"]
        if not ok:
            continue
        rg = stat(ok, "retrieval_plus_generation_ms")
        tr = stat(ok, "transcribe_ms")
        if not rg:
            continue
        label = (labels or {}).get(value, value)
        if baseline is None:
            baseline = rg[1]
            delta = ""
        else:
            delta = f"   {rg[1] - baseline:+.0f} ms vs first row"
        print(f"{label:40} {rg[0]:>4} {rg[1]:>13.0f} {rg[2]:>9.0f} "
              f"{(tr[1] if tr else 0):>15.0f}{delta}")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: analyze_by_question.py latency_wav.csv [more.csv ...]")
    rows = [r for r in load(sys.argv[1:]) if r.get("path") == "wav"]
    if not rows:
        sys.exit("no path=wav rows found")

    table("Per question (does the cost track real rewriting?)",
          rows, "question_index", PROMPTS)
    table("Per history depth (does it grow with history, or stay flat?)",
          rows, "history_turns")

    retried = [r for r in rows if r.get("attempts") not in ("", "1")]
    if retried:
        print(f"\nWARNING: {len(retried)} rows took more than one attempt; "
              "their times include retry sleeps.")

    print("\nReading it:")
    print("  q3 much slower than q2/q4/q5  -> cost tracks actual rewriting")
    print("  q2..q5 all similar            -> the condensing call is expensive")
    print("                                   regardless of whether it rewrites")
    print("  rising with history_turns     -> longer history also costs time")
    print("  flat across history_turns     -> the penalty is per-turn, not cumulative")


if __name__ == "__main__":
    main()
