import threading
import numpy as np
from faster_whisper import WhisperModel

class Transcriber:
    def __init__(self, size="base", compute_type="int8"):
        self.model = WhisperModel(size, device="cpu", compute_type=compute_type)
        self._lock = threading.Lock()  # one transcription at a time

    def transcribe(self, audio: np.ndarray, language=None):
        with self._lock:
            segments, info = self.model.transcribe(
                audio, language=language, beam_size=1,
                vad_filter=False, condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        return text, info.language, float(info.language_probability)