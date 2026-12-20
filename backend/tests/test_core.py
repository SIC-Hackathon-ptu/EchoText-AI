import struct
import numpy as np
import pytest
from backend.protocol import parse_packet
from backend.session import Session
from backend.vad import UtteranceSegmenter

def test_parse_packet():
    pcm = np.array([1, -2, 3], dtype="<i2").tobytes()
    seq, ts, out = parse_packet(struct.pack("<Id", 7, 1.5) + pcm)
    assert seq == 7 and ts == 1.5 and out.tolist() == [1, -2, 3]

def test_bad_packet():
    with pytest.raises(ValueError):
        parse_packet(b"short")

def test_sessions_do_not_share_state():
    a, b = Session(), Session()
    a.sound_cooldowns["alarm"] = 123.0
    assert b.sound_cooldowns == {}

def _chunks(x, n=1600):
    for i in range(0, len(x), n):
        yield (x[i:i + n] * 32767).astype(np.int16)

def _tone(seconds, amp=0.2):
    t = np.arange(int(16000 * seconds)) / 16000
    return amp * np.sin(2 * np.pi * 220 * t)

def test_silence_gives_no_utterance():
    seg = UtteranceSegmenter()
    got = []
    for c in _chunks(np.zeros(32000)):
        got += seg.feed(c)
    assert got == []

def test_one_burst_gives_one_utterance():
    seg = UtteranceSegmenter()
    audio = np.concatenate([np.zeros(8000), _tone(1.0), np.zeros(16000)])
    got = []
    for c in _chunks(audio):
        got += seg.feed(c)
    assert len(got) == 1
    assert 1.0 < len(got[0]) / 16000 < 3.0

def test_flush_finishes_open_utterance():
    seg = UtteranceSegmenter()
    for c in _chunks(_tone(1.0)):
        seg.feed(c)
    assert seg.active
    assert seg.flush() is not None
    assert not seg.active