import struct
import numpy as np

HEADER = struct.Struct("<Id")  # uint32 seq + float64 timestamp = 12 bytes

def parse_packet(data: bytes):
    """Return (seq, timestamp, int16 samples) or raise ValueError."""
    body = len(data) - HEADER.size
    if body <= 0 or body % 2:
        raise ValueError("bad packet size")
    seq, ts = HEADER.unpack_from(data, 0)
    pcm = np.frombuffer(data, dtype="<i2", offset=HEADER.size)
    return seq, ts, pcm