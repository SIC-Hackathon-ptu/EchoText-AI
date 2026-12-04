# Attention Router

> **Hackathon Prototype (Samsung Innovation Campus)** — Accessibility-focused attention routing for deaf and hard-of-hearing (DHH) users.

> *"DHH people can miss moments when someone is trying to get their attention, and existing sound alerts are too noisy and unreliable to trust. We make sure genuine attention attempts reach the user at the right time, in the right way, without overwhelming them."*

## Honest Disclaimers & Limitations

- **NOT a safety alarm replacement:** Attention Router is a research/hackathon prototype and must **not** be relied upon as a life-safety or emergency alarm system (smoke, fire, carbon monoxide, traffic, medical alerts).
- **Does not replace sign language interpreters:** It is an attention-routing aid, not a full communication or interpretation solution.
- **Accuracy drops in noisy rooms:** Background noise, overlapping speakers, and room reverberation degrade speech recognition. Whisper in particular can mishear or drop short isolated names (especially Hindi, Punjabi, and Hinglish names) — Phase 2 adds fuzzy/phonetic text matching and Phase 6 adds experimental audio-embedding comparison against enrolled recordings.
- **Evidence & Scope:** Design motivation draws on the University of Michigan ASSETS 2023 3-week field study with 10 DHH participants (false alarms causing users to ignore alerts; requests for personalization and name recognition) plus informal conversations with 15–20 DHH individuals (explicitly informal feedback, not a formal study).
- **Personalization is central:** Sensitivity, alert style, and registered names are user-configurable because one fixed threshold does not fit everyone.

## Privacy

- **Zero disk storage for live listening:** Microphone audio is streamed in ~0.5 s chunks into a short in-memory ring buffer (`audio.ring_buffer_seconds` in `backend/config.yaml`) and discarded immediately as new audio arrives. No live audio is written to disk.
- **Offline after model download:** Once Silero VAD (bundled) and `faster-whisper` weights are downloaded on first run, inference runs completely locally on your machine.

## Architecture (Phase 1)

```text
Browser Mic (getUserMedia + AudioWorklet)
  └─▶ Resample to 16 kHz mono PCM16 (~0.5 s chunks) + [chunk_seq, client_sent_ms]
        └─▶ WebSocket (/ws/listen)
              └─▶ In-memory Ring Buffer (15 s max) + Silero VAD (ONNX, 32 ms frames)
                    └─▶ Speech segment finalized on silence hangover (350 ms)
                          └─▶ faster-whisper (base/small, int8 CPU, language auto-detect)
                                └─▶ JSON transcript + latency breakdown → Live UI
```

### Latency Measurement

Each ~0.5 s audio chunk carries a monotonic `chunk_seq` and `client_sent_ms` (`performance.now()`). When a speech segment completes, the backend returns `trigger_chunk_seq` and its own monotonic timing (`stt_ms`, `vad_hangover_ms`, `server_total_ms`). The browser computes `e2e_client_ms = performance.now() - sentAt[trigger_chunk_seq]`, avoiding any clock skew between devices. Target end-to-end latency on a laptop CPU is **< 2000 ms**.

## Setup (Windows & Linux)

### Prerequisites
- Python **3.11** (or `uv`)
- Node.js **18+** and `npm`

### 1. Backend setup

**Windows (PowerShell):**
```powershell
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
*(Or with standard Python 3.11: `py -3.11 -m venv .venv`, activate, `pip install -r requirements.txt`.)*

**Linux / macOS (bash):**
```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Frontend setup
```bash
cd frontend
npm install
cd ..
```

## Running Phase 1

Open two terminals in the project root:

**Terminal 1 — Backend (FastAPI + WebSocket on port 8000):**

Windows:
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000
```
Linux:
```bash
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
*(Note: on the very first run, `faster-whisper` downloads the configured `base` model from Hugging Face; subsequent runs work offline.)*

**Terminal 2 — Frontend (Vite dev server on port 5173):**
```bash
npm --prefix frontend run dev
```

Open **http://localhost:5173** in Chrome/Edge/Firefox and click **Start Listening**.

## Running Tests

Windows:
```powershell
.\.venv\Scripts\pytest.exe backend/tests -v
```
Linux:
```bash
.venv/bin/pytest backend/tests -v
```
