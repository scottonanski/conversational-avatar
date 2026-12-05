"""Audio — mic input, speech recognition, speech synthesis slots.

STT: faster-whisper if importable, else unavailable (reason reported).
TTS: kokoro if importable, else espeak-ng binary if present, else unavailable.
No hard audio-model deps: everything lazy, coordinator never crashes.

Voicebox finding (measured Dec 2026): Meta Voicebox is research-only, never
publicly released — no weights, no API, cannot be used. Open-source
flow-matching descendants (F5-TTS, Fish Speech, XTTS, Chatterbox) are the
real upgrade path. Kokoro-82M (Apache-2.0, CPU realtime) stays the
lightweight baseline per plan.
"""
import shutil
import subprocess
import wave

SR = 16000


def stt_backend():
    try:
        __import__("faster_whisper")
        return "faster-whisper"
    except Exception as e:
        return "unavailable (faster-whisper not installed: %s)" % e


def tts_backend():
    try:
        __import__("kokoro")
        return "kokoro"
    except Exception:
        pass
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak-ng"
    return "unavailable (kokoro not installed, espeak-ng binary absent)"


def record_seconds(path, seconds=4.0, sr=SR):
    """Blocking mic capture to 16-bit mono WAV. Raises with plain message."""
    import sounddevice as sd
    import numpy as np
    frames = int(seconds * sr)
    rec = sd.rec(frames, samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(rec).tobytes())
    return path


def transcribe(wav_path):
    """Returns text or None. Never raises; reason goes to callers log."""
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        return None, "stt unavailable: %s" % e
    try:
        model = WhisperModel("tiny", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(wav_path))
        return " ".join(s.text for s in segments).strip(), "faster-whisper/tiny"
    except Exception as e:
        return None, "stt failed: %s" % e


def synthesize(text, out_path):
    """TTS to WAV. Returns (path|None, backend-or-reason). Never raises."""
    try:
        from kokoro import KPipeline
        import soundfile as sf
        pipe = KPipeline(lang_code="a")
        chunks = [c for _, _, c in pipe(text[:600], voice="af_heart")]
        if not chunks:
            return None, "kokoro produced no audio"
        import numpy as np
        audio = np.concatenate(
            [c if isinstance(c, np.ndarray) else np.asarray(c) for c in chunks])
        sf.write(str(out_path), audio, 24000)
        return out_path, "kokoro/af_heart"
    except Exception as e:
        kokoro_reason = str(e)
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe:
        try:
            subprocess.run([exe, "-v", "en", "-s", "175", "-w", str(out_path),
                            text[:600]], timeout=30, check=True)
            return out_path, "espeak-ng"
        except Exception as e2:
            return None, "espeak-ng failed: %s (kokoro: %s)" % (e2, kokoro_reason)
    return None, "tts unavailable (kokoro: %s; no espeak binary)" % kokoro_reason


def play_wav(wav_path):
    try:
        import sounddevice as sd
        import soundfile as sf
        data, sr = sf.read(str(wav_path))
        sd.play(data, sr)
        sd.wait()
    except Exception as e:
        return "playback skipped: %s" % e
    return "played"
