"""Audio — mic capture, STT (faster-whisper, lazy), TTS (audio.cpp Kokoro
bf_emma subprocess — zero new deps, resident-voice path), playback clock."""
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

SOULX = Path("/home/scott/Development/facial-animation-research/soulx-flashhead")
AUDIOCPP = SOULX / "audiocpp_cli"
KOKORO = SOULX / "models" / "Kokoro-82M-GGUF" / "Kokoro-82M-GGUF" / "kokoro-82m-q8_0.gguf"
SR = 16000
_stt = None


def stt_backend():
    try:
        __import__("faster_whisper")
        return "faster-whisper"
    except Exception as e:
        return "unavailable (%s)" % e


def record_seconds(path, seconds=4.0, sr=SR):
    import sounddevice as sd
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(rec).tobytes())
    return path


def mic_level(seconds=1.0, sr=SR):
    import sounddevice as sd
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return float(np.abs(rec).mean())


def transcribe(wav_path, model="tiny"):
    global _stt
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        return None, "stt unavailable: %s" % e
    try:
        if _stt is None:
            _stt = WhisperModel(model, device="cpu", compute_type="int8")
        segs, _ = _stt.transcribe(str(wav_path), beam_size=1)
        return " ".join(s.text for s in segs).strip(), "faster-whisper/%s" % model
    except Exception as e:
        return None, "stt failed: %s" % e


def synthesize(text, out_path, voice="bf_emma", lang="en-gb"):
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(AUDIOCPP), "--task", "tts", "--family", "kokoro_tts",
                            "--model", str(KOKORO), "--backend", "cpu", "--mode", "offline",
                            "--text", text[:600], "--voice-id", voice, "--language", lang,
                            "--out", str(out_path)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not Path(out_path).exists():
            return None, "tts failed rc=%d: %s" % (r.returncode, (r.stderr or "")[-300:])
        return out_path, "kokoro/%s %.2fs" % (voice, time.perf_counter() - t0)
    except Exception as e:
        return None, "tts error: %s" % e


class Player:
    """Async playback with a readable clock for A/V sync."""

    def __init__(self, wav_path):
        import soundfile as sf
        self.data, self.sr = sf.read(str(wav_path))
        if getattr(self.data, "ndim", 1) > 1:
            self.data = self.data.mean(axis=1)
        self.t0 = None

    def start(self):
        import sounddevice as sd
        sd.play(self.data, self.sr)
        self.t0 = time.perf_counter()
        return self.t0

    def pos(self):
        return 0.0 if self.t0 is None else time.perf_counter() - self.t0

    def duration(self):
        return len(self.data) / self.sr

    @staticmethod
    def stop():
        import sounddevice as sd
        sd.stop()
