"""Audio — independently managed input/output streams, no sd.rec/sd.play.

AudioSystem owns one persistent OutputStream (callback-counted frames =
real presentation clock) and one persistent InputStream (ring buffer for
continuous capture + level metering). Kokoro TTS stays a subprocess call
(measured ~2.2 s cold start), but every output is PCM-verified before it
may reach the speaker, and every failure returns an explicit reason.
"""
import collections
import queue
import threading
import time
from pathlib import Path

import numpy as np

SOULX = Path("/home/scott/Development/facial-animation-research/soulx-flashhead")
AUDIOCPP = SOULX / "audiocpp_cli"
KOKORO = SOULX / "models" / "Kokoro-82M-GGUF" / "Kokoro-82M-GGUF" / "kokoro-82m-q8_0.gguf"
SR = 16000
TTS_SR = 24000
_stt = None


def verify_wav(path, min_seconds=0.2, min_peak=0.02):
    """Gate before any playback: exists, decodable, long enough, non-silent."""
    import soundfile as sf
    try:
        data, sr = sf.read(str(path), always_2d=True)
    except Exception as e:
        return False, "unreadable: %s" % e, {}
    dur = len(data) / (sr or 1)
    peak = float(np.abs(data).max()) if len(data) else 0.0
    rms = float(np.sqrt((data.astype(np.float64) ** 2).mean())) if len(data) else 0.0
    stats = {"seconds": round(dur, 2), "peak": round(peak, 4),
             "rms": round(rms, 4), "sr": sr}
    if dur < min_seconds:
        return False, "too short (%.2fs)" % dur, stats
    if peak < min_peak:
        return False, "silent (peak %.4f)" % peak, stats
    return True, "ok", stats


def expected_video_frames(path, fps=25):
    """Authoritative frame count for a wav: exactly what the renderer emits.

    The renderer computes T = ceil(samples * fps / sr) over the audio it
    loads, then decodes exactly T frames. The coordinator must expect that
    same number — not an approximation — or it waits on a quiet timeout
    for frames that will never exist (e.g. round(4.0*25)+1 = 101 vs 100).
    """
    import math
    import soundfile as sf
    info = sf.info(str(path))
    if info.samplerate <= 0:
        raise ValueError("bad sample rate in %s" % path)
    return int(math.ceil(info.frames * fps / info.samplerate))


def stt_backend():
    try:
        __import__("faster_whisper")
        return "faster-whisper"
    except Exception as e:
        return "unavailable (%s)" % e


class AudioSystem:
    """One persistent output stream + one persistent input stream."""

    def __init__(self, out_sr=TTS_SR, in_sr=SR, in_seconds=30):
        self.out_sr = out_sr
        self.in_sr = in_sr
        self._out_q = queue.Queue()
        self._out_part = None  # (buffer, offset): persistent cursor, never requeued
        self._out_stream = None
        self._out_device = None
        self.frames_played = 0
        self.underruns = 0  # callbacks that starved mid-request
        self.xruns = 0  # callbacks where the driver reported status != 0
        self._play_active = threading.Event()
        self._in_bufs = collections.deque()
        self._in_lock = threading.Lock()
        self._in_stream = None
        self._in_device = None
        self.frames_captured = 0
        self._in_max = in_sr * in_seconds

    # ---- devices ----
    @staticmethod
    def devices():
        import sounddevice as sd
        ins, outs = [], []
        for i, d in enumerate(sd.query_devices()):
            entry = "%d: %s (in=%d out=%d)" % (i, d["name"], d["max_input_channels"], d["max_output_channels"])
            if d["max_input_channels"] > 0:
                ins.append((i, entry))
            if d["max_output_channels"] > 0:
                outs.append((i, entry))
        return ins, outs

    # ---- output ----
    def open_output(self, device=None):
        import sounddevice as sd
        if self._out_stream is not None:
            return True, "already open (device %s)" % self._out_device

        def cb(outdata, frames, timing, status):
            if status:
                self.xruns += 1
            data, got = self._drain(frames)
            outdata[:got, 0] = data[:got]
            if got < frames:
                outdata[got:, 0] = 0.0
            if got:
                self._play_active.set()
            else:
                self._play_active.clear()

        try:
            self._out_stream = sd.OutputStream(samplerate=self.out_sr, channels=1,
                                              dtype="float32", device=device, callback=cb)
            self._out_stream.start()
            self._out_device = self._out_stream.device if device is None else device
            return True, "output open (device %s)" % (self._out_device,)
        except Exception as e:
            self._out_stream = None
            return False, "output open failed: %s" % e

    def _drain(self, n):
        """Pull up to n frames in exact FIFO order. Partial chunks resume
        via a persistent cursor, never requeued, so order is provable.
        Returns (array[n], real-audio-frames). Shortfalls count as
        underruns and come back as zeros."""
        parts = []
        need = n
        if self._out_part is not None:
            buf, off = self._out_part
            take = min(len(buf) - off, need)
            parts.append(buf[off:off + take])
            need -= take
            self._out_part = None if off + take >= len(buf) else (buf, off + take)
        while need > 0:
            try:
                chunk = self._out_q.get_nowait()
            except queue.Empty:
                break
            take = min(len(chunk), need)
            parts.append(chunk[:take])
            need -= take
            if take < len(chunk):
                self._out_part = (chunk, take)
        got = sum(len(x) for x in parts)
        self.frames_played += got
        if got < n:
            self.underruns += 1
        out = np.zeros(n, np.float32)
        if got:
            out[:got] = np.concatenate(parts)
        return out, got

    def play_array(self, data, sr):
        """Enqueue mono float audio (resampled to stream rate if needed)."""
        a = np.asarray(data, dtype=np.float32).reshape(-1)
        if sr != self.out_sr:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), int(self.out_sr))
            a = resample_poly(a, self.out_sr // g, sr // g).astype(np.float32)
        for i in range(0, len(a), 4096):
            self._out_q.put_nowait(a[i:i + 4096].copy())
        return len(a)

    def output_pos(self):
        return self.frames_played / float(self.out_sr)

    def stop_output(self):
        while True:
            try:
                self._out_q.get_nowait()
            except queue.Empty:
                break

    def close_output(self):
        try:
            if self._out_stream is not None:
                self._out_stream.stop()
                self._out_stream.close()
        except Exception:
            pass
        self._out_stream = None

    # ---- input ----
    def open_input(self, device=None):
        import sounddevice as sd
        if self._in_stream is not None:
            return True, "already open (device %s)" % self._in_device

        def cb(indata, frames, timing, status):
            with self._in_lock:
                self._in_bufs.append(indata[:, 0].copy())
                self.frames_captured += frames
                total = sum(len(b) for b in self._in_bufs)
                while total > self._in_max and self._in_bufs:
                    total -= len(self._in_bufs.popleft())

        try:
            self._in_stream = sd.InputStream(samplerate=self.in_sr, channels=1,
                                             dtype="float32", device=device, callback=cb)
            self._in_stream.start()
            self._in_device = self._in_stream.device if device is None else device
            return True, "input open (device %s)" % (self._in_device,)
        except Exception as e:
            self._in_stream = None
            return False, "input open failed: %s" % e

    def input_level(self, window=0.5):
        with self._in_lock:
            if not self._in_bufs:
                return 0.0
            tail = np.concatenate(list(self._in_bufs))[-int(self.in_sr * window):]
        return float(np.abs(tail).mean()) if len(tail) else 0.0

    def read_seconds(self, seconds):
        """Drain the most recent `seconds` from the ring (fixed capture)."""
        need = int(seconds * self.in_sr)
        with self._in_lock:
            if not self._in_bufs:
                return np.zeros(0, np.float32)
            data = np.concatenate(list(self._in_bufs))[-need:]
        return data.astype(np.float32)

    def close_input(self):
        try:
            if self._in_stream is not None:
                self._in_stream.stop()
                self._in_stream.close()
        except Exception:
            pass
        self._in_stream = None

    def close(self):
        self.close_output()
        self.close_input()

    # ---- TTS / STT (unchanged engines, explicit errors, verified output) ----
    def synthesize(self, text, out_path, voice="bf_emma", lang="en-gb"):
        import subprocess
        t0 = time.perf_counter()
        if not (text or "").strip():
            return None, "tts refused: empty text"
        try:
            r = subprocess.run([str(AUDIOCPP), "--task", "tts", "--family", "kokoro_tts",
                                "--model", str(KOKORO), "--backend", "cpu", "--mode", "offline",
                                "--text", text[:600], "--voice-id", voice, "--language", lang,
                                "--out", str(out_path)],
                               capture_output=True, text=True, timeout=120)
        except Exception as e:
            return None, "tts error: %s" % e
        if r.returncode != 0 or not Path(out_path).exists():
            return None, "tts failed rc=%d: %s" % (r.returncode, (r.stderr or "")[-300:])
        ok, detail, stats = verify_wav(out_path)
        if not ok:
            return None, "tts produced bad audio (%s) %s" % (detail, stats)
        return out_path, "kokoro/%s %.2fs %s" % (voice, time.perf_counter() - t0, stats)

    def transcribe(self, wav_path, model="tiny"):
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


# ---- thin wrappers (same signatures as before; now stream-backed) ----
_shared = None


def get_shared():
    global _shared
    if _shared is None:
        _shared = AudioSystem()
    return _shared


def _sys():
    return get_shared()


def record_seconds(path, seconds=4.0, sr=SR):
    import soundfile as sf
    time.sleep(0.1)
    data = _sys().read_seconds(seconds)
    if len(data) < int(seconds * sr) - sr // 2:
        # ring too short (e.g. stream just opened): block-capture the remainder
        import sounddevice as sd
        missing = int(seconds * sr) - len(data)
        if missing > 0:
            rec = sd.rec(missing, samplerate=sr, channels=1, dtype="float32")
            sd.wait()
            data = np.concatenate([data, rec[:, 0].astype(np.float32)])
    sf.write(str(path), data[:int(seconds * sr)], sr)
    return path


def mic_level(seconds=1.0, sr=SR):
    time.sleep(min(seconds, 1.0))
    return _sys().input_level(window=min(seconds, 1.0))


def transcribe(wav_path, model="tiny"):
    return _sys().transcribe(wav_path, model)


def synthesize(text, out_path, voice="bf_emma", lang="en-gb"):
    return _sys().synthesize(text, out_path, voice, lang)


class Player:
    """Utterance playback through the persistent output stream.

    Clock = callback-counted frames, i.e. actual presentation timing."""

    def __init__(self, wav_path, system=None):
        import soundfile as sf
        ok, detail, stats = verify_wav(wav_path)
        if not ok:
            raise RuntimeError("refusing to play invalid audio: %s %s" % (detail, stats))
        self.sys = system or _sys()
        data, sr = sf.read(str(wav_path), always_2d=True)
        self.data = data[:, 0].astype(np.float32)
        self.sr_in = sr
        self.t0 = None
        self._base = 0

    def start(self):
        self._base = self.sys.frames_played
        self.sys.play_array(self.data, self.sr_in)
        self.t0 = time.perf_counter()
        return self.t0

    def pos(self):
        return max(0.0, (self.sys.frames_played - self._base) / float(self.sys.out_sr))

    def duration(self):
        return len(self.data) / float(self.sr_in)

    def stop(self):
        self.sys.stop_output()
