from collections import deque
import numpy as np

SR = 16000

class UtteranceSegmenter:
    """Cuts a stream of PCM16 chunks into utterances using an adaptive energy threshold."""

    def __init__(self, min_rms=0.01, ratio=3.0, silence_s=0.7,
                 min_s=0.3, max_s=15.0, preroll_chunks=3):
        self.min_rms = min_rms          # absolute floor for "speech"
        self.ratio = ratio              # speech must be this many times louder than the noise floor
        self.silence_samples = int(silence_s * SR)
        self.min_samples = int(min_s * SR)
        self.max_samples = int(max_s * SR)
        self.noise = 0.005              # running estimate of background level
        self.active = False             # True while inside an utterance
        self.preroll = deque(maxlen=preroll_chunks)  # keeps the start of words
        self.buf, self.n, self.silence = [], 0, 0

    def feed(self, pcm):
        """Take one int16 chunk. Return a list of finished utterances (float32 arrays)."""
        x = pcm.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
        is_speech = rms > max(self.min_rms, self.noise * self.ratio)
        out = []

        if not self.active:
            if is_speech:
                self.active = True
                self.buf = list(self.preroll) + [x]
                self.n = sum(len(c) for c in self.buf)
                self.silence = 0
            else:
                self.noise = 0.95 * self.noise + 0.05 * rms
                self.preroll.append(x)
        else:
            self.buf.append(x)
            self.n += len(x)
            self.silence = 0 if is_speech else self.silence + len(x)
            if self.silence >= self.silence_samples or self.n >= self.max_samples:
                utt = self.flush()
                if utt is not None:
                    out.append(utt)
        return out

    def flush(self):
        """Finish the current utterance now (also used for the 'flush' control message)."""
        if not self.active:
            return None
        audio = np.concatenate(self.buf)
        spoken = self.n - self.silence
        self.active = False
        self.buf, self.n, self.silence = [], 0, 0
        self.preroll.clear()
        return audio if spoken >= self.min_samples else None