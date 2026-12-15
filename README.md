# Attention Router

> **Hackathon Prototype (Samsung Innovation Campus)** — Accessibility-focused attention routing for deaf and hard-of-hearing (DHH) users.

> *"DHH people can miss moments when someone is trying to get their attention, and existing sound alerts are too noisy and unreliable to trust. We make sure genuine attention attempts reach the user at the right time, in the right way, without overwhelming them."*

## Honest Disclaimers & Limitations

- **NOT a safety alarm replacement:** Attention Router is a research/hackathon prototype and must **not** be relied upon as a life-safety or emergency alarm system (smoke, fire, carbon monoxide, traffic, medical alerts).
- **Does not replace sign language interpreters:** It is an attention-routing aid, not a full communication or interpretation solution.
- **Accuracy drops in noisy rooms:** Background noise, overlapping speakers, and room reverberation degrade speech recognition. Whisper in particular can mishear or drop short isolated names (especially Hindi, Punjabi, and Hinglish names) — Method A adds fuzzy/phonetic text matching plus one-tap alias learning, and Method B adds experimental voice-sample comparison.
- **Method B (Audio Enrollment) is experimental, speaker-dependent, and weaker in noise:** It uses Meta AI's pretrained `Wav2Vec 2.0 Base` (`torchaudio.pipelines.WAV2VEC2_BASE`, layer 8 embeddings + subsequence DTW cosine similarity) to compare incoming speech against 3–5 user-recorded name samples. Because it compares acoustic/phonetic embeddings against your recorded samples, it works best for the speaker who recorded them and drops in accuracy in noisy rooms.
- **Evidence & Scope:** Design motivation draws on the University of Michigan ASSETS 2023 3-week field study with 10 DHH participants (false alarms causing users to ignore alerts; requests for personalization and name recognition) plus informal conversations with 15–20 DHH individuals (explicitly informal feedback, not a formal study).
- **Personalization is central:** Sensitivity, alert style, learned aliases, and registered names are user-configurable because one fixed threshold does not fit everyone.

## Privacy & Debug Audio Warning

- **Zero disk storage by default:** Microphone audio is streamed in ~0.5 s chunks into a short in-memory ring buffer (`audio.ring_buffer_seconds` in `backend/config.yaml`) and discarded immediately as new audio arrives. No live audio is written to disk unless you explicitly enable the DEBUG-ONLY option below.
- **DEBUG-ONLY WAV recording (off by default):** To inspect the exact 16 kHz mono PCM16 audio segments reaching Whisper, you can set `AR_DEBUG__SAVE_AUDIO=true` (or `AR_DEBUG_SAVE_AUDIO=true`) before starting the backend. Each speech segment will be saved to `data/debug/*.wav` and a warning banner will appear in the UI. **Delete all files in `data/debug/` as soon as you finish debugging.**
- **Offline after model download:** Once Silero VAD (bundled) and `faster-whisper` weights (`tiny`, `base`, or `small`) are downloaded on first run, inference runs completely locally on your machine.

## Architecture (Phases 1–4)

```text
Browser Mic (getUserMedia + AudioWorklet)
  └─▶ Native 16 kHz AudioContext when supported (fallback: 5-tap LPF + resampler) → PCM16 (~0.5 s)
        └─▶ WebSocket (/ws/listen, with automatic reconnect on drop)
              └─▶ In-memory Ring Buffer (15 s max) + Silero VAD (ONNX, 32 ms frames, RMS gate)
                    ├─▶ RoomLoudnessMonitor (rolling ambient baseline → raised voice)
                    ├─▶ YAMNet TFLite (alarm, siren, shout/yell, door knock)
                    └─▶ faster-whisper + Method A/B + RepetitionTracker (~5 s)
                          └─▶ Triage Engine (backend/triage/config.yaml) → HIGH / MEDIUM / LOW
                                └─▶ Alert delivery + Why card + Alert Load & Event Log CSV
```

### Triage Engine, Safeguards & Phase 4 Signals

- All weights, thresholds, and feedback step sizes live in [backend/triage/config.yaml](backend/triage/config.yaml) (implemented in [backend/triage/engine.py](backend/triage/engine.py)).
- **Sensitivity trade-off:** Default sensitivity (`0.65`) leans toward alerting because for a DHH user a missed attention attempt is worse than an occasional false alert. To avoid jarring full-screen flash interruptions from Whisper homophones or common-word aliases (e.g., `"I use my laptop"`), **both** solo fuzzy/phonetic matches **and** common-English-word aliases (`alias_fuzzy`) are capped at `MEDIUM` unless backed by corroborating evidence.
- **Feedback floor:** Repeated **Not me** taps lower sensitivity and contributing weights down to configurable floors (`min_sensitivity: 0.15`, `min_weight_multiplier: 0.35`) and display a floor warning in the UI so alerts cannot be silently disabled.
- **Phase 4 supporting signals (each shown in the score breakdown):**
  - **Repetition ([repetition.py](backend/detection/repetition.py)):** detects the same name repeated within `5.0 s`.
  - **Raised voice ([loudness.py](backend/audio/loudness.py)):** compares segment RMS against a rolling 40th-percentile ambient room baseline.
  - **Critical sounds ([sound_events.py](backend/audio/sound_events.py)):** YAMNet TFLite (`ai-edge-litert`) over 4 urgent classes (`alarm`, `siren`, `shout_yell`, `door_knock`), including loud non-speech bursts.
- **Alert levels & Event Log:** `HIGH` triggers flash + vibration + notification; `MEDIUM` triggers notification + short vibration; `LOW` logs quietly. The **Event Log & Alert Load** tab shows alerts triggered, false alarm count, alerts per hour, and CSV export.

### Profiles, Alias Learning, Method B & Name Matching

- Profiles are saved locally as JSON in `data/profiles/<profile_id>.json` (no cloud sync).
- Users can register names and nicknames in **Latin**, **Devanagari** (`देवनागरी`), and **Gurmukhi** (`ਗੁਰਮੁਖੀ`), pick alert preferences (`flash`, `vibration`, `notification`), choose a speech language mode (`auto_restricted` over `en`, `hi`, `pa`, or fixed `en` / `hi` / `pa`), and adjust sensitivity.
- **Alias learning:** On any Why card that did not match, click **Yes it was me** to confirm and save what Whisper heard (e.g., `"I use"` for `"Ayush"`) as a learned alias. Saved aliases appear as removable chips in Profile.
- **Method A (Text):** Converts Devanagari/Gurmukhi variants into Latin, applies Indic-English phonetic normalization, consonant skeleton, Double Metaphone, and `rapidfuzz` over 1–3 word sliding windows.
- **Method B (Audio · Experimental):** Record 3–5 samples per name in Profile (stored locally under `data/profiles/<profile_id>_samples/`). Compares live speech segments against enrolled samples using `WAV2VEC2_BASE` layer-8 embeddings and subsequence DTW cosine similarity. Both Method A and Method B scores appear on every Why card.
- Registered names and learned aliases are passed to `faster-whisper` via `initial_prompt` and `hotwords`.
- Default `stt.model_size` in `backend/config.yaml` is `"base"` (`beam_size=1`, `int8`). You can switch between `"tiny"`, `"base"`, and `"small"` in `backend/config.yaml` or directly in the Listen UI.

## Offline Evaluation (Text-Only vs. Audio-Only vs. Combined vs. Triage + Curve)

Place labeled 16 kHz (or any rate) PCM16 WAV clips in `data/eval_clips/positive/` and `data/eval_clips/negative/`, then run:

```powershell
.\.venv\Scripts\python.exe -m backend.eval.run_eval --eval-dir data/eval_clips --output data/eval_results.csv --curve-output data/eval_curve.csv
```
*(Linux: `.venv/bin/python -m backend.eval.run_eval --eval-dir data/eval_clips --output data/eval_results.csv --curve-output data/eval_curve.csv`)*

Reports recall, false alerts per hour, and average latency for `text_only`, `audio_only`, `combined`, and `triage`, and sweeps sensitivity (`0.10`–`0.95`) to output a recall vs. false-alerts-per-hour curve CSV. If no clips exist, it reports that clearly without inventing numbers.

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

## Running (Phases 1 & 2)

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
*(Note: on the very first run, `faster-whisper` downloads the configured `tiny` model from Hugging Face; subsequent runs work offline.)*

**Terminal 2 — Frontend (Vite dev server on port 5173):**
```bash
npm --prefix frontend run dev
```

Open **http://localhost:5173** in Chrome/Edge/Firefox, add your names in **Profile & Names**, then click **Start Listening** in **Listen & Why Cards**.

## Running Tests

Windows:
```powershell
.\.venv\Scripts\pytest.exe backend/tests -v
```
Linux:
```bash
.venv/bin/pytest backend/tests -v
```
