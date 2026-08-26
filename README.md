# NAO Neurodiversity RAG

A voice-driven conversational agent for the NAO humanoid robot that talks
about neurodiversity (autism, ADHD, dyslexia, and related topics) using a
Retrieval-Augmented Generation (RAG) pipeline over a small curated
knowledge base. NAO listens, transcribes speech locally with Whisper,
retrieves relevant context from a Chroma vector database, generates a
short spoken-style answer with an LLM, and speaks it back with matching
gestures and eye contact.

## Architecture

Two processes, talking over plain HTTP:

```
 body_client/nao_client.py                 brain_server/rag_server.py
 (run on the laptop, talks to NAO)          (run on a host PC, FastAPI)
 ┌───────────────────────────┐   audio      ┌────────────────────────────┐
 │ qi session -> NAO robot    │  (wav) --->  │ Whisper STT                │
 │  - wake/stand/push-recovery│              │  -> LangChain retrieval    │
 │  - ALSpeakingMovement      │   answer     │     chain (Chroma vector   │
 │    (gestures)              │  (text) <--- │     DB + Gemini embeddings)│
 │  - ALTracker (eye contact) │              │  -> LLM (Claude/Gemini)    │
 │  - mic recording, silence  │              │     generates short spoken │
 │    detection               │              │     answer                │
 └───────────────────────────┘              └────────────────────────────┘
```

- **`body_client/nao_client.py`** — runs on the Windows laptop that has a
  physical/network connection to the NAO robot (via Aldebaran's `qi`
  SDK). Handles the robot side: connecting to NAO, waking/standing him
  up, configuring gesture behavior and eye-contact tracking, recording
  the microphone until the person stops talking, and speaking the
  server's answer back out loud.
- **`brain_server/rag_server.py`** — a FastAPI server (can run on the
  same laptop or a separate host PC) that does all the "thinking":
  transcribes incoming audio with OpenAI Whisper, retrieves relevant
  chunks from a local ChromaDB vector store, and generates a short,
  friendly, spoken-style answer with an LLM.
- **`brain_server/ingest_neurodata.py`** — one-time (or re-run-as-needed)
  script that builds the vector database from the PDFs in
  `brain_server/data/`.

See [CHANGELOG.md](CHANGELOG.md) for the full build history, including a
physical safety incident and the fixes that came out of it.

## Prerequisites

- Python 3.10+ (Windows)
- [`ffmpeg`](https://ffmpeg.org/) on your `PATH` — required by Whisper for
  audio decoding
- A NAO robot running NAOqi (tested against 2.8.7.7), reachable over the
  network
- [`qi`](https://pypi.org/project/libqi-windows/) — Aldebaran's official
  `qi` wheels are Linux-only, so on Windows install the third-party
  `libqi-windows` PyPI package instead
- API keys for:
  - **Google Gemini** (`GOOGLE_API_KEY`) — used for embeddings (and
    optionally generation in `test_rag_text.py`)
  - **Anthropic Claude** (`ANTHROPIC_API_KEY`) — used for answer
    generation in `rag_server.py`

## Setup

1. Clone the repo and create a virtual environment:

   ```bash
   git clone https://github.com/eustacewired/nao_neuro_RAG.git
   cd nao_neuro_RAG
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r brain_server/requirements.txt
   ```

3. Create `brain_server/.env` with your API keys (this file is
   git-ignored — never commit it):

   ```
   GOOGLE_API_KEY=your-gemini-key-here
   ANTHROPIC_API_KEY=your-anthropic-key-here
   ```

4. Build the vector database from the source PDFs (`brain_server/data/`
   currently contains autism, ADHD, and robot-assisted-therapy research
   papers). Run this from inside `brain_server/`:

   ```bash
   cd brain_server
   python ingest_neurodata.py
   ```

   This chunks the PDFs, embeds them with Gemini, and writes the result
   to `brain_server/neuro_db/`. It batches requests (90 chunks per
   minute) to stay under Gemini's free-tier rate limit — expect it to
   pause for ~65 seconds between batches on a full re-ingest.

5. Edit the robot connection settings at the top of
   `body_client/nao_client.py`:

   ```python
   NAO_IP = "10.5.17.237"   # your NAO's IP
   NAO_PORT = 9561          # check your NAOqi instance's port (not always 9559)
   SERVER_IP = "127.0.0.1"  # IP of the machine running rag_server.py
   ```

## Running

Start the brain server first (from the repo root):

```bash
python brain_server/rag_server.py
```

This loads the Whisper model and connects to the Chroma vector DB, then
listens on `http://0.0.0.0:8000`.

Then, on the laptop connected to NAO:

```bash
python body_client/nao_client.py
```

NAO will wake up, stand, speak a fixed introduction, then loop: listen
until you stop talking (press **Enter** when done, or pause for ~2.2s),
send the recording to the brain server, and speak back the answer with
matching gestures.

If NAO isn't reachable, `nao_client.py` falls back to **text-only mode**
so you can still exercise the mic → Whisper → RAG → LLM pipeline without
the robot physically present.

### Testing the RAG pipeline without audio

`test_rag_text.py` exercises the same retrieval chain as `rag_server.py`
but skips FastAPI, Whisper, and audio entirely — just type a question in
the terminal. Run it from the repo root so the `brain_server/neuro_db`
path resolves correctly:

```bash
python test_rag_text.py
```

## Project structure

```
nao_neuro_RAG/
├── body_client/
│   └── nao_client.py        # robot-side: qi connection, mic, gestures, TTS
├── brain_server/
│   ├── data/                # source PDFs used to build the knowledge base
│   ├── neuro_db/            # persisted Chroma vector store (generated)
│   ├── ingest_neurodata.py  # builds/rebuilds the vector database
│   ├── rag_server.py        # FastAPI server: Whisper + RAG + LLM
│   ├── requirements.txt
│   └── .env                 # API keys (git-ignored, not committed)
├── test_rag_text.py         # text-only REPL for testing retrieval/generation
├── CHANGELOG.md             # full build history and known open items
└── README.md
```

## Safety notes

NAO experienced a real physical instability incident during development
(caught before falling). The fixes are already integrated into
`nao_client.py`:

- Waking motors and returning to a stable standing posture immediately
  after disabling `ALAutonomousLife` (which otherwise relaxes NAO's
  motors)
- Enabling `ALMotion.setPushRecoveryEnabled(True)` for active balance
  correction during gestures
- Live joint-temperature monitoring (`check_joint_temperatures`) across
  arm and leg joints
- Live foot-pressure monitoring (`check_foot_contact`) to catch
  front-of-foot lift/rocking before it becomes a fall

Gesture mode is controlled by `GESTURE_MODE` in `nao_client.py`.
`"contextual"` has been tested stable; `"random"` is untested on this
robot and should be treated cautiously the first time. See
[CHANGELOG.md](CHANGELOG.md) sections 7–8 for the full incident writeup.

## Project history: earlier prototypes

This repo is the third and current iteration of this project. Earlier
prototypes live as sibling folders in the wider `SocialRobotics`
workspace (outside this git repo, not tracked here), kept for reference:

- **`tests/`** — the very first connectivity checks against NAO via
  `qi`, predating any RAG code: `py3NAOtest.py` just connects and says
  a line out loud to confirm the `qi`/NAOqi connection works at all;
  `wave.py` is a basic scripted arm-wave using raw `ALMotion.setAngles`
  calls, with no safety checks (no push recovery, no temperature/foot
  monitoring) -- superseded by the safety-hardened motion handling in
  `body_client/nao_client.py`.
- **`RAG_anthropic/`** and **`neuro_rag/`** — the original from-scratch
  RAG pipeline (`rag_pipeline.py` + `nao_demo.py`), corresponding to
  changelog section 2. No LangChain: manual paragraph chunking, a
  scikit-learn `TfidfVectorizer` for retrieval, cosine similarity for
  ranking, and a direct `anthropic.Anthropic()` client call for
  generation. `neuro_rag/` is a later cleanup pass of `RAG_anthropic/`
  (same code, knowledge-base `.txt` files moved into a `knowledge_base/`
  subfolder). Both use a small, original, strengths-based knowledge base
  (5 `.txt` files: neurodiversity overview, autism, ADHD,
  dyslexia/dyspraxia, inclusive language) written to avoid copyright
  issues and clinical/deficit framing -- the same framing goal carried
  forward into this repo's PDF-based knowledge base. This TF-IDF
  approach was replaced by the LangChain + ChromaDB real-embeddings
  pipeline in `brain_server/` because TF-IDF is purely keyword-based
  (it has no notion that "car" and "automobile" are related), which
  matters more as the knowledge base grows past a handful of short
  files.

## Known open items

- Knowledge base is currently clinical/academic-only; direction agreed
  but not yet implemented: add peer-support/ally-oriented content aimed
  at people around neurodivergent individuals (the project's actual
  target audience), without removing the existing factual PDFs.
- Whisper's `"base"` model occasionally mis-transcribes speech;
  upgrading to `"small"` has been considered but not yet implemented.
- Autonomous boot-time connection (NAO auto-starting and connecting to
  the brain server on power-up, without a laptop manually running the
  client) is a discussed goal, not yet built.
