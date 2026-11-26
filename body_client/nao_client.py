# body_client/nao_client.py (Run on your Windows laptop, talks to NAO over qi)
#
# Flow:
#   1. Connect to NAO via qi
#   2. Wake motors + stand (Autonomous Life relaxes him, so we undo that)
#   3. Fetch and speak the fixed intro from the brain server
#   4. Loop: record mic -> send audio to brain server -> speak the answer
#      -> repeat, since the brain server's prompt already appends a
#      follow-up question to each answer

import os
import time
import queue
import numpy as np
import requests
import latency_log

try:
    import qi
except ImportError as _qi_import_error:
    # qi not installed: substitute a stand-in whose Session() raises
    # RuntimeError -- the exact error main() already catches to switch into
    # TEXT-ONLY mode. main() itself is left untouched.
    _qi_reason = f"qi not installed: {_qi_import_error}"

    class qi:
        @staticmethod
        def Session():
            raise RuntimeError(_qi_reason)

# ---- CONFIG: edit these for your setup ----
NAO_IP = "10.5.17.237"
NAO_PORT = 9561
SERVER_IP = "127.0.0.1"  # laptop running rag_server.py -- 127.0.0.1 if same machine
SERVER_URL = f"http://{SERVER_IP}:8000"
AUDIO_FILE = "nao_input.wav"

# Gesture control, now via ALSpeakingMovement (the current, non-deprecated
# service for this -- ALAnimatedSpeech's old "bodyLanguageMode" config dict
# was deprecated since NAOqi 2.4 in favor of this).
#   "contextual"  -- gestures matched to sentence content. TESTED STABLE
#                    via the old deprecated API: 7 clean exchanges, temps
#                    flat 38-42C, no incidents. Worth re-testing via this
#                    proper API to confirm it's equally stable here.
#   "random"      -- short neutral animations, not content-matched.
#                    UNTESTED on this robot -- treat cautiously the first
#                    time, same as any new mode.
#   "disabled"    -- no gestures at all (uses setEnabled(False)).
GESTURE_MODE = "contextual"

# --- Silence-detection tuning ---
# SILENCE_THRESHOLD: mic volume below this counts as "quiet". Room-dependent --
#   if it cuts you off mid-sentence, RAISE this. If it never seems to stop
#   listening, LOWER this. 300-800 is a typical laptop-mic range.
SILENCE_THRESHOLD = 500
# How long a pause has to last before we auto-stop, IF you forget to press
# Enter. Since Enter is now the primary "I'm done" signal, this can afford
# to be more patient -- it's just a safety net, not the main mechanism.
SILENCE_DURATION = 2.2
# Safety cap so it can't listen forever if something goes wrong.
MAX_LISTEN_SECONDS = 20
# ---------------------------------------------


def check_joint_temperatures(session, warn_above=55):
    """
    Reads live temperature sensors for the joints most involved in
    arm/gesture movement, via ALMemory. NAO doesn't officially publish
    a single 'this is dangerous' number in the docs I have access to,
    so treat `warn_above` as a heuristic starting point (55C), not a
    guaranteed safe/unsafe line -- the more useful signal is watching
    these numbers CLIMB steadily over a session, which suggests heat
    is building up faster than it's dissipating.
    """
    # Arm joints (gesture-driving) + leg joints (push-recovery/balance --
    # these run hot when NAO is actively correcting balance during
    # gestures, even if the arms themselves read totally normal).
    joints = [
        "RShoulderPitch", "RShoulderRoll", "RElbowRoll", "RElbowYaw",
        "LShoulderPitch", "LShoulderRoll", "LElbowRoll", "LElbowYaw",
        "RHipPitch", "RHipRoll", "RKneePitch", "RAnklePitch", "RAnkleRoll",
        "LHipPitch", "LHipRoll", "LKneePitch", "LAnklePitch", "LAnkleRoll",
    ]
    try:
        memory = session.service("ALMemory")
    except Exception as e:
        print(f"Could not reach ALMemory for temperature check: {e}")
        return

    print("--- Joint temperatures (C) ---")
    any_warm = False
    for joint in joints:
        key = f"Device/SubDeviceList/{joint}/Temperature/Sensor/Value"
        try:
            temp = memory.getData(key)
            flag = "  <-- WARM" if temp >= warn_above else ""
            if flag:
                any_warm = True
            print(f"  {joint}: {temp:.1f}{flag}")
        except Exception:
            print(f"  {joint}: unavailable")

    if any_warm:
        print(f"One or more joints at/above {warn_above}C -- consider a "
              f"break before continuing with gestures.\n")
    else:
        print()


def check_foot_contact(session, lift_warning_kg=0.15):
    """
    Reads NAO's foot pressure sensors (FSRs -- Force Sensing Resistors,
    4 per foot: front-left, front-right, rear-left, rear-right). If the
    FRONT sensors read near-zero while the REAR sensors show real weight,
    that foot's toes are lifted off the ground and he's rocking back onto
    his heels -- exactly the instability pattern you described.
    """
    try:
        memory = session.service("ALMemory")
    except Exception as e:
        print(f"Could not reach ALMemory for foot contact check: {e}")
        return

    print("--- Foot contact (kg per sensor) ---")
    for foot in ["LFoot", "RFoot"]:
        try:
            fl = memory.getData(f"Device/SubDeviceList/{foot}/FSR/FrontLeft/Sensor/Value")
            fr = memory.getData(f"Device/SubDeviceList/{foot}/FSR/FrontRight/Sensor/Value")
            rl = memory.getData(f"Device/SubDeviceList/{foot}/FSR/RearLeft/Sensor/Value")
            rr = memory.getData(f"Device/SubDeviceList/{foot}/FSR/RearRight/Sensor/Value")
            front_total = fl + fr
            rear_total = rl + rr
            lifted = "  <-- FRONT LIFTED" if (front_total < lift_warning_kg and rear_total > lift_warning_kg) else ""
            print(f"  {foot}: front={front_total:.2f}kg rear={rear_total:.2f}kg{lifted}")
        except Exception:
            print(f"  {foot}: unavailable")
    print()


def record_until_silence(output_filename):
    """
    Records from the laptop's mic, starting as soon as you begin speaking.
    Stops on whichever comes first:
      - you press Enter (instant, no waiting -- use this when you know
        you're done)
      - you've paused for SILENCE_DURATION seconds (automatic fallback,
        for when you forget to press Enter)
    """
    import sounddevice as sd
    import wave
    import msvcrt  # Windows-only: lets us check for a keypress without blocking

    fs = 16000  # 16kHz is what Whisper expects
    block_duration = 0.1  # process audio in 100ms chunks
    block_size = int(fs * block_duration)
    silence_chunks_needed = int(SILENCE_DURATION / block_duration)
    max_chunks = int(MAX_LISTEN_SECONDS / block_duration)

    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata.copy())

    frames_recorded = []
    silence_counter = 0
    speech_started = False
    total_chunks = 0

    print("Listening... (press Enter when you're done, or I'll wait for a pause)")

    with sd.InputStream(samplerate=fs, channels=1, dtype="int16",
                         blocksize=block_size, callback=callback):
        latency_log.mark("rec_start")
        latency_log.note("stop_reason", "max_listen")  # overwritten below if we break early
        while total_chunks < max_chunks:
            # Check for Enter key press (non-blocking -- doesn't pause the loop)
            if msvcrt.kbhit():
                key = msvcrt.getch()
                if key in (b"\r", b"\n") and speech_started:
                    print("(stopped early -- Enter pressed)")
                    latency_log.note("stop_reason", "enter")
                    break

            chunk = q.get()
            frames_recorded.append(chunk)
            total_chunks += 1

            volume = np.abs(chunk).mean()

            if volume > SILENCE_THRESHOLD:
                if not speech_started:
                    latency_log.mark("speech_first")
                latency_log.mark("last_loud")  # overwritten by every loud chunk
                speech_started = True
                silence_counter = 0
            elif speech_started:
                silence_counter += 1

            if speech_started and silence_counter >= silence_chunks_needed:
                latency_log.note("stop_reason", "silence")
                break
        latency_log.mark("rec_stop")

    print("Got it, thinking...")

    audio_data = np.concatenate(frames_recorded, axis=0)
    with wave.open(output_filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(audio_data.tobytes())
    latency_log.mark("wav_written")


def get_intro():
    """Fetches the fixed introduction text from the brain server."""
    try:
        response = requests.get(f"{SERVER_URL}/intro")
        return response.json().get("answer")
    except Exception as e:
        print(f"Could not reach brain server for intro: {e}")
        return "Hi, I'm NAO. I'm having trouble reaching my brain server right now."


def ask_brain(filename):
    """Sends recorded audio to the brain server, gets back question + answer text."""
    try:
        with open(filename, "rb") as f:
            files = {"audio": (filename, f, "audio/wav")}
            latency_log.mark("req_sent")
            response = requests.post(f"{SERVER_URL}/ask", files=files)
            latency_log.mark("resp_received")
        latency_log.note("http_status", response.status_code)
        if response.status_code == 200:
            return response.json()
        print(f"Server returned status {response.status_code}")
        latency_log.note("error", f"HTTP {response.status_code}: {response.text[:200]}")
        return None
    except Exception as e:
        print(f"Network error talking to brain server: {e}")
        latency_log.note("error", f"{type(e).__name__}: {e}")
        return None


def main():
    print("Connecting to NAO...")
    session = None
    animated_speech = None
    tts = None
    try:
        session = qi.Session()
        session.connect(f"tcp://{NAO_IP}:{NAO_PORT}")
        tts = session.service("ALTextToSpeech")

        # ALAnimatedSpeech wraps TTS and automatically adds gestures while
        # NAO talks -- but WHICH gestures (and whether any happen at all)
        # is actually governed by ALSpeakingMovement, the current
        # (non-deprecated) service for this. Configure it once here.
        animated_speech = session.service("ALAnimatedSpeech")
        try:
            speaking_movement = session.service("ALSpeakingMovement")
            if GESTURE_MODE == "disabled":
                speaking_movement.setEnabled(False)
            else:
                speaking_movement.setEnabled(True)
                speaking_movement.setMode(GESTURE_MODE)  # "contextual" or "random"
        except Exception as e:
            print(f"Could not configure ALSpeakingMovement: {e}")

        # Disabling Autonomous Life (below) relaxes his motors -- so first
        # get a handle on ALMotion, ready to wake him back up right after.
        motion = None
        try:
            motion = session.service("ALMotion")
        except Exception as e:
            print(f"Could not reach ALMotion: {e}")

        # Stop Autonomous Life from interrupting speech
        try:
            life = session.service("ALAutonomousLife")
            if life.getState() != "disabled":
                life.setState("disabled")
        except Exception:
            pass  # not critical if this service isn't available

        # Disabling Autonomous Life relaxes his motors (drops to rest) --
        # explicitly wake him back up and put him in a stable standing
        # posture, THEN enable push recovery for balance safety during
        # gestures. This is the fix for "NAO speaks in rest position".
        if motion is not None:
            try:
                motion.wakeUp()
                posture = session.service("ALRobotPosture")
                posture.goToPosture("Stand", 0.8)
                motion.setPushRecoveryEnabled(True)
            except Exception as e:
                print(f"Could not wake/stand NAO or enable push recovery: {e}")

        # Eye contact: ALTracker (not a standalone "ALFaceTracking" service --
        # that name doesn't exist in this NAOqi generation) makes NAO's
        # head/eyes follow a detected face.
        try:
            tracker = session.service("ALTracker")
            tracker.registerTarget("Face", 0.1)  # 0.1m ~ typical face width
            tracker.track("Face")
        except Exception as e:
            print(f"Face tracking not available: {e}")

        print("Connected to NAO. Starting conversation.\n")
    except RuntimeError as e:
        print(f"Could not reach NAO ({e})")
        print("Running in TEXT-ONLY mode -- everything else will be tested normally,\n"
              "answers will just print here instead of NAO speaking them.\n")

    def speak(text):
        """Speaks via NAO if connected (with gestures + eye contact already
        running in the background), otherwise just prints -- lets you test
        the full mic -> Whisper -> RAG -> Gemini pipeline without the robot
        physically present. Gesture behavior itself was already configured
        once via ALSpeakingMovement above, so no per-call config needed."""
        print(f"NAO: {text}")
        if animated_speech is not None:
            animated_speech.say(text)
        elif tts is not None:
            tts.say(text)

    intro = get_intro()
    speak(intro)

    question_index = 0  # resets per process; get_intro() above reset server history
    while True:
        question_index += 1
        latency_log.start_exchange()
        record_until_silence(AUDIO_FILE)
        result = ask_brain(AUDIO_FILE)
        latency_log.write_row(question_index, result)

        if result and result.get("ok") is False:
            print(f"GENERATION FAILED: {result.get('error')}")

        if os.path.exists(AUDIO_FILE):
            os.remove(AUDIO_FILE)

        if not result:
            speak("Sorry, I'm having trouble reaching my brain right now.")
            continue

        question = result.get("question", "")
        answer = result.get("answer", "")

        print(f"Heard: {question}")

        if answer:
            speak(answer)
            if animated_speech is not None and session is not None:
                check_joint_temperatures(session)
                check_foot_contact(session)


if __name__ == "__main__":
    main()