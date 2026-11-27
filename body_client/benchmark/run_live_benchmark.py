# body_client/benchmark/run_live_benchmark.py
#
# PATH (b): you read the same prompts aloud into the real laptop mic,
# N times (default 5). Uses the client's own record_until_silence(), so the
# recording / endpointing columns (wait_for_speech, speaking, endpoint_wait,
# wav_write) are filled in. Rows are tagged path=live.
#
# Let the silence detector end each recording -- don't press Enter -- or
# endpoint_wait_ms won't include the SILENCE_DURATION wait (stop_reason
# column will say "enter" for those rows).
#
#   vashuo\Scripts\python.exe body_client\benchmark\run_live_benchmark.py --runs 5 --device 1
#
# Pass --device (index from `python -m sounddevice`; a name substring fails
# if it matches several host APIs, e.g. MME and WDM-KS). Indexes differ
# between machines, and the OS default
# can silently be a virtual mic that records near-silence (rows would then 
# show stop_reason=max_listen).

import argparse
import os
import pathlib
import sys

import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # so we can import from body_client/

import latency_log
from nao_client import record_until_silence, ask_brain, SERVER_URL, AUDIO_FILE

latency_log.ENABLED = True


def reset_history():
    response = requests.get(f"{SERVER_URL}/intro", timeout=10)
    response.raise_for_status()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--csv", default="latency_live.csv")
    parser.add_argument("--device", default=None,
                        help='input device: index (e.g. 1) or part of its name (e.g. "Conexant"). '
                             'Default: the OS default input, which may be a virtual device '
                             'such as "Steam Streaming Mic". List devices: python -m sounddevice')
    args = parser.parse_args()
    latency_log.CSV_PATH = args.csv

    # record_until_silence() opens sd.InputStream without a device argument,
    # so it uses sounddevice's default -- set that default here instead of
    # editing the client.
    import sounddevice as sd
    if args.device is not None:
        device = int(args.device) if args.device.isdigit() else args.device
        sd.default.device = (device, sd.default.device[1])
    print(f"Input device: {sd.query_devices(kind='input')['name']}")

    prompts = [line.strip() for line in (HERE / "prompts.txt").read_text().splitlines() if line.strip()]

    for run in range(1, args.runs + 1):
        run_id = f"{latency_log.RUN_ID}-r{run:02d}"
        reset_history()
        input(f"\n=== Run {run}/{args.runs}: press Enter to start ===")
        for question_index, text in enumerate(prompts, start=1):
            print(f'\nRead aloud:  "{text}"')
            latency_log.start_exchange()
            record_until_silence(AUDIO_FILE)
            result = ask_brain(AUDIO_FILE)
            latency_log.write_row(question_index, result, path="live", run_id=run_id)

            if os.path.exists(AUDIO_FILE):
                os.remove(AUDIO_FILE)

            if result and result.get("ok"):
                print(f"Heard: {result.get('question')}")
            else:
                print(f"FAILED: {(result or {}).get('error') or 'no response (see message above)'}")


if __name__ == "__main__":
    main()
