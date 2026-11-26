# body_client/benchmark/run_wav_benchmark.py
#
# PATH (a): posts the same synthesized question WAVs to /ask, in the same
# order, N times (default 30). Measures transcription + retrieval/generation
# + transport reproducibly; the microphone stages are skipped, so their
# columns stay empty and the rows are tagged path=wav.
#
# Before each run, GET /intro resets the server's chat history, so question 1
# of every run starts from empty history (the condensing call is skipped).
#
#   1. powershell -ExecutionPolicy Bypass -File body_client\benchmark\make_prompt_wavs.ps1
#   2. start the brain server (from the repo root)
#   3. vashuo\Scripts\python.exe body_client\benchmark\run_wav_benchmark.py --runs 30

import argparse
import pathlib
import sys

import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # so we can import from body_client/

import latency_log
from nao_client import ask_brain, SERVER_URL

latency_log.ENABLED = True  # this script exists to log; no env var needed


def reset_history():
    """Unlike nao_client.get_intro(), this raises if the server is unreachable:
    a run whose history wasn't reset must not be recorded as if it was."""
    response = requests.get(f"{SERVER_URL}/intro", timeout=10)
    response.raise_for_status()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--csv", default="latency_wav.csv")
    args = parser.parse_args()
    latency_log.CSV_PATH = args.csv

    wavs = sorted((HERE / "wavs").glob("*.wav"))
    if not wavs:
        sys.exit("No WAVs in body_client/benchmark/wavs -- run make_prompt_wavs.ps1 first.")
    print(f"{len(wavs)} prompts x {args.runs} runs -> {args.csv}")

    for run in range(1, args.runs + 1):
        run_id = f"{latency_log.RUN_ID}-r{run:02d}"
        reset_history()
        for question_index, wav in enumerate(wavs, start=1):
            latency_log.start_exchange()
            result = ask_brain(str(wav))
            latency_log.write_row(question_index, result, path="wav", run_id=run_id)

            if result and result.get("ok"):
                server_ms = result["timing"]["server_total_ms"]
                status = f"ok  server {server_ms:.0f} ms"
            else:
                status = f"FAILED  {(result or {}).get('error') or 'no response (see message above)'}"
            print(f"run {run:2d}/{args.runs}  q{question_index}  {status}")


if __name__ == "__main__":
    main()
