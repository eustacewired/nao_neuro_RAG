# body_client/latency_log.py
#
# Per-exchange latency logging for the NAO pipeline.
#
# OFF unless the environment variable NAO_TIMING=1 is set. When off, every
# function below returns immediately, so the client behaves exactly as before.
#
# Client-side points in time are stored with time.perf_counter() (monotonic,
# high resolution -- only differences between two of them mean anything).
# The one wall-clock value per row comes from time.time().

import csv
import os
import time
import uuid
from datetime import datetime, timezone

ENABLED = os.environ.get("NAO_TIMING") == "1"
CSV_PATH = os.environ.get("NAO_TIMING_CSV", "latency.csv")

# One id per process run, e.g. "20261126-213005-a1b2c3".
RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

COLUMNS = [
    "run_id", "path", "question_index", "timestamp_utc",
    "ok", "error", "http_status", "attempts", "history_turns", "stop_reason",
    # client, human-dependent (how the person spoke -- not system latency)
    "wait_for_speech_ms",            # recording started -> first loud chunk
    "speaking_ms",                   # first loud chunk  -> last loud chunk
    # client, system
    "endpoint_wait_ms",              # last loud chunk   -> recording stopped
    "wav_write_ms",                  # recording stopped -> WAV written
    "round_trip_ms",                 # request sent      -> response received
    # server (measured inside rag_server.py)
    "server_total_ms",
    "transcribe_ms",
    "condense_ms",                   # 0 when history_turns == 0 (step skipped)
    "retrieve_ms",
    "generate_ms",
    "retrieval_plus_generation_ms",  # condense + retrieve + generate; kept for comparability with pre-split data
    "condensed_chars",               # 0 when condense was skipped
    "condensed_question",            # condensed question text, truncated; "" when skipped
    "condense_fallback",             # True if guard discarded the model's output; "" when skipped
    # derived
    "transport_overhead_ms",         # round_trip - server_total
    "last_speech_to_answer_ms",      # last loud chunk -> response received
]

_marks = {}  # name -> perf_counter() value
_notes = {}  # name -> any value (status codes, error text, ...)


def start_exchange():
    """Clear the previous exchange's data and note the wall-clock start."""
    if not ENABLED:
        return
    _marks.clear()
    _notes.clear()
    _notes["timestamp_utc"] = datetime.fromtimestamp(time.time(), timezone.utc).isoformat(timespec="milliseconds")


def mark(name):
    """Record 'now' for a named boundary. Calling again overwrites it."""
    if ENABLED:
        _marks[name] = time.perf_counter()


def note(name, value):
    if ENABLED:
        _notes[name] = value


def _span(a, b):
    """Milliseconds from mark a to mark b, or '' if either is missing."""
    if a in _marks and b in _marks:
        return round((_marks[b] - _marks[a]) * 1000, 1)
    return ""


def write_row(question_index, result, path="live", run_id=None):
    """Append one CSV row for this exchange. `result` is the server's JSON
    (or None if the request failed before a usable response came back).
    `run_id` defaults to this process's RUN_ID; the benchmark runners pass
    one per pass through the prompt list."""
    if not ENABLED:
        return
    result = result or {}
    timing = result.get("timing", {})

    round_trip = _span("req_sent", "resp_received")
    server_total = timing.get("server_total_ms", "")
    overhead = ""
    if round_trip != "" and server_total != "":
        overhead = round(round_trip - server_total, 1)

    # The server's error wins; otherwise any client-side error (network, HTTP).
    error = result.get("error") or _notes.get("error") or ""

    row = {
        "run_id": run_id or RUN_ID,
        "path": path,
        "question_index": question_index,
        "timestamp_utc": _notes.get("timestamp_utc", ""),
        "ok": result.get("ok") is True,
        "error": str(error).replace("\n", " "),
        "http_status": _notes.get("http_status", ""),
        "attempts": timing.get("attempts", ""),
        "history_turns": timing.get("history_turns", ""),
        "stop_reason": _notes.get("stop_reason", ""),
        "wait_for_speech_ms": _span("rec_start", "speech_first"),
        "speaking_ms": _span("speech_first", "last_loud"),
        "endpoint_wait_ms": _span("last_loud", "rec_stop"),
        "wav_write_ms": _span("rec_stop", "wav_written"),
        "round_trip_ms": round_trip,
        "server_total_ms": server_total,
        "transcribe_ms": timing.get("transcribe_ms", ""),
        "condense_ms": timing.get("condense_ms", ""),
        "retrieve_ms": timing.get("retrieve_ms", ""),
        "generate_ms": timing.get("generate_ms", ""),
        "retrieval_plus_generation_ms": timing.get("retrieval_plus_generation_ms", ""),
        "condensed_chars": timing.get("condensed_chars", ""),
        "condensed_question": timing.get("condensed_question", ""),
        "condense_fallback": timing.get("condense_fallback", ""),
        "transport_overhead_ms": overhead,
        "last_speech_to_answer_ms": _span("last_loud", "resp_received"),
    }

    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
