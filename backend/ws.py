import asyncio
import json
import logging
import numpy as np
from fastapi import APIRouter, WebSocket
from .protocol import parse_packet
from .session import Session

log = logging.getLogger("echotext")
router = APIRouter()

def _queue_utterance(s: Session, audio):
    try:
        s.utt_queue.put_nowait(audio)
    except asyncio.QueueFull:
        s.dropped_utterances += 1

async def consume(ws: WebSocket, s: Session):
    """Stage 1: fast. Runs VAD on each chunk and never waits for the model."""
    while True:
        item = await s.queue.get()
        if item is None:                       # flush control, kept in order with audio
            utt = s.segmenter.flush()
            utterances = [utt] if utt is not None else []
        else:
            seq, ts, pcm = item
            utterances = s.segmenter.feed(pcm)
            if seq % 25 == 0:
                rms = float(np.sqrt(np.mean((pcm / 32768.0) ** 2)))
                await ws.send_text(json.dumps({
                    "type": "status", "seq": seq, "rms": round(rms, 4),
                    "dropped": s.dropped,
                }))
        for u in utterances:
            _queue_utterance(s, u)
        if s.segmenter.active != s.speaking:
            s.speaking = s.segmenter.active
            await ws.send_text(json.dumps({"type": "vad_state", "speaking": s.speaking}))

async def transcribe_worker(ws: WebSocket, s: Session, transcriber):
    """Stage 2: slow. Runs Whisper in a thread so the event loop stays free."""
    n = 0
    while True:
        audio = await s.utt_queue.get()
        try:
            text, lang, prob = await asyncio.to_thread(transcriber.transcribe, audio, s.language)
            if text:
                n += 1
                await ws.send_text(json.dumps({
                    "type": "transcript", "id": n, "text": text,
                    "language": lang, "language_prob": round(prob, 2),
                    "duration": round(len(audio) / 16000, 2),
                }))
        except Exception:
            log.exception("transcription failed (session %s)", s.id)

@router.websocket("/ws/listen")
async def listen(ws: WebSocket):
    await ws.accept()
    s = Session()
    transcriber = ws.app.state.transcriber
    tasks = [
        asyncio.create_task(consume(ws, s)),
        asyncio.create_task(transcribe_worker(ws, s, transcriber)),
    ]
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                try:
                    pkt = parse_packet(msg["bytes"])
                except ValueError:
                    continue
                s.received += 1
                try:
                    s.queue.put_nowait(pkt)
                except asyncio.QueueFull:
                    s.dropped += 1
            elif msg.get("text"):
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                kind = data.get("type")
                if kind == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))
                elif kind == "flush":
                    try:
                        s.queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass
                elif kind == "config":
                    s.language = data.get("language") or None
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)