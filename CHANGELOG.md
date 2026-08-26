# Changelog — NAO Neurodiversity RAG Project

Full journey from initial environment setup through the current working,
safety-tested state. Written to be usable either as one thorough commit
message for the current snapshot, or as a guide for splitting the current
working tree into several logical commits (e.g. via Claude Code).

---

## 1. Environment setup

- Installed `qi` on Windows via the third-party `libqi-windows` PyPI
  package, since Aldebaran's official `qi` wheels are Linux-only.
- Confirmed `qi` works against NAOqi 2.8.7.7 over `tcp://<NAO_IP>:9561`
  (not the older default port 9559 -- this robot/lab's NAOqi instance
  listens on 9561).
- Installed `ffmpeg` as a system dependency, required by Whisper for
  audio decoding (`FileNotFoundError: [WinError 2]` without it).

## 2. RAG pipeline, first pass (raw/TF-IDF)

- Built a from-scratch RAG pipeline (`rag_pipeline.py`) with no framework:
  manual chunking, `scikit-learn` TF-IDF vectorization for retrieval,
  cosine similarity for ranking.
- Wrote an original, strengths-based knowledge base (5 files covering
  neurodiversity overview, autism, ADHD, dyslexia/dyspraxia, inclusive
  language) to avoid copyright issues and clinical/deficit framing.
- Wired retrieval output into an LLM call for grounded generation.

## 3. Migrated to a more capable existing pipeline

- Adopted a pre-existing split-architecture repo
  (`brain_server/` + `body_client/`) using LangChain, ChromaDB (real
  embeddings, not TF-IDF), Whisper (speech-to-text), and FastAPI.
- Fixed an incomplete `requirements.txt` (missing `fastapi`, `uvicorn`,
  `openai-whisper`, `langchain-chroma`, `langchain-classic`,
  `langchain-core`, `langchain-google-genai`, `python-multipart`).
- Fixed a working-directory/path mismatch between `ingest_neurodata.py`
  (expects to run from inside `brain_server/`) and `rag_server.py`
  (expects to run from the repo root).
- Rewrote `body_client/nao_client.py` from the old Python 2.7
  `naoqi`/`ALProxy` pattern to the working `qi` pattern established in
  step 1.

## 4. LLM provider: Gemini <-> Anthropic

- Initial generation LLM: Gemini (`gemini-3.6-flash` after an earlier
  model name, `gemini-2.5-flash`, was retired for new users).
- Hit transient Gemini 503 "high demand" errors on the free tier; added
  `invoke_with_retry()` (retry with backoff, only on 503/UNAVAILABLE).
- Temporarily swapped generation to `ChatAnthropic` (kept Gemini
  embeddings for retrieval, since the existing vector DB was built with
  them) after getting Anthropic trial credits.
- Hit an Anthropic "credit balance too low" error despite a non-zero
  console balance -- traced to a known key/billing-sync quirk, not an
  actual empty balance; resolved by regenerating the API key.
- Currently reverted to Gemini as the generation LLM; `ChatAnthropic`
  import left in place for an easy swap back once billing is confirmed
  stable.

## 5. Conversational UX

- Added a fixed `/intro` endpoint (canned introduction, no LLM call --
  fast and can't fail).
- Rewrote the system prompt to enforce short (2-3 sentence), spoken-style,
  jargon-free answers ending in a follow-up question, replacing an
  earlier prompt that produced long, citation-heavy, clinical-sounding
  answers.
- Project framing decision: target audience is **people around**
  neurodivergent individuals (peers, family, teachers) rather than
  neurodivergent individuals themselves -- system prompt and future
  knowledge base additions should reflect this.

## 6. Listening / audio input

- Replaced a fixed 5-second recording window with silence-detection
  (`record_until_silence()` using `sounddevice` + a volume threshold),
  so recording length adapts to how long the person actually talks.
- Added a manual Enter-key stop (`msvcrt`, Windows-only) as the primary
  "I'm done talking" signal, with silence-detection as a fallback for
  when Enter isn't pressed -- fixes both premature cutoffs during
  natural pauses and sluggish waits after finishing.

## 7. Safety incident and fixes (physical stability)

- **Incident:** NAO became increasingly unstable during an animated-speech
  session and had to be caught before reaching the floor; joints went
  limp (his own fall-protection response).
- Root-caused to two compounding issues:
  1. Disabling `ALAutonomousLife` (done to stop it interrupting speech)
     also relaxes NAO's motors; without an explicit wake-up afterward, he
     was speaking from a relaxed/rest state. Fixed by adding
     `motion.wakeUp()` + `posture.goToPosture("Stand", 0.8)` immediately
     after disabling Autonomous Life.
  2. No active balance correction during gestures. Fixed by enabling
     `motion.setPushRecoveryEnabled(True)`.
- Added `check_joint_temperatures()` (via `ALMemory`), later expanded
  from arm joints only to include all leg joints, after NAO's own
  thermal-protection system reported an overheating right knee that the
  arm-only check had been missing entirely.
- Added `check_foot_contact()` (via foot FSR pressure sensors) after a
  reported front-of-foot lift/rocking sensation during gestures --
  confirmed real, recurring (if self-correcting) instability events that
  hadn't caused a fall but were real signal worth tracking.

## 8. Gesture mode investigation

- Found a real, reproducible difference between calling
  `ALAnimatedSpeech.say(text)` with no configuration (SDK default) vs.
  explicitly passing `{"bodyLanguageMode": "contextual"}`: the bare
  default caused two separate near-fall incidents; explicit `"contextual"`
  ran stable across a 7-exchange test with flat joint temperatures.
- Discovered `ALAnimatedSpeech`'s `bodyLanguageMode` config dict has been
  deprecated since NAOqi 2.4 in favor of `ALSpeakingMovement`. Migrated
  to the current API: `ALSpeakingMovement.setEnabled()` /
  `.setMode("contextual")`, configured once at startup, with
  `ALAnimatedSpeech.say(text)` now called plain (no per-call config).
- Re-tested the exact question that caused the earlier near-fall
  ("physiological brain differences") through the new API path -- ran
  clean, suggesting the deprecated code path itself (not just
  default-vs-contextual) was the less reliable one on this NAOqi version.

## 9. Eye contact and expressiveness

- Fixed a non-existent `ALFaceTracking` service reference (this NAOqi
  generation uses `ALTracker` with `registerTarget("Face", faceSize)` +
  `track("Face")` instead).
- Added eye-color feedback: subscribed to `ALFaceDetection`'s
  `"FaceDetected"` ALMemory key, fading `FaceLeds` to green when a face
  is actively detected and white when not, via a background `ALMemory`
  event subscription.

## 10. Documentation

- Created `LEARNING_LOG.md`: a living reference of CS/programming
  concepts covered during this build (classes/objects, RPC, sockets/ports,
  RAG, TF-IDF, env vars, git secrets, concurrency/queues, robot safety
  systems), each with a plain explanation, real-world analogy, and code
  example drawn from this actual project. Intended to be updated at
  future milestones.

---

## Known open items (not yet done)

- Knowledge base still uses the original clinical/academic PDFs
  (autism, ADHD, robot-assisted-therapy research papers); direction
  agreed but not yet implemented: add peer-support/ally-oriented content
  aimed at people around neurodivergent individuals, without removing
  the existing factual PDFs.
- Whisper `"base"` model occasionally mis-transcribes speech; considered
  but not yet implemented: upgrade to `"small"` for better accuracy.
- Autonomous boot-time connection (NAO auto-starting and connecting to
  the brain server on power-up, without a laptop manually running the
  client) discussed early on as a goal; not yet built.
