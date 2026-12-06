"""Audio — independently managed input/output streams, no sd.rec/sd.play.

AudioSystem owns one persistent OutputStream (with a callback sample cursor) and one persistent InputStream (ring buffer for
continuous capture and level metering). Kokoro lives in a session-owned CPU
server. Synthesized audio is verified before it may reach the speaker.
"""
import collections
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.config import ROOT, settings

KOKORO_DIR = Path(__file__).resolve().parents[2] / "third_party/audio.cpp"
KOKORO_MODEL = KOKORO_DIR.parents[1] / "models/kokoro" / "kokoro-82m-q8_0.gguf"
SR = 16000
TTS_SR = 24000
_stt = None
_stt_lock = threading.Lock()


def load_transcriber(model=None):
    global _stt
    with _stt_lock:
        if _stt is None:
            from faster_whisper import WhisperModel

            config = settings()["speech_recognition"]
            model = model or ROOT / config["model"]
            _stt = WhisperModel(str(model), device=config["device"], compute_type=config["precision"])
        return _stt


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


MAX_SPEECH_SECONDS = 30
MAX_TTS_CHARACTERS = 600


@dataclass
class Playback:
    total: int
    consumed: int = 0
    cancelled: bool = False
    dac_end: float | None = None
    dac_segments: list = field(default_factory=list)
    pending: collections.deque = field(default_factory=collections.deque)
    chunk_offset: int = 0

    def position(self, stream_time, sample_rate, *, hold_last_sample=False):
        from bisect import bisect_right

        segments = self.dac_segments
        if not segments:
            return self.consumed / sample_rate
        i = bisect_right(segments, stream_time, key=lambda segment: segment[0]) - 1
        if i < 0:
            return 0.0
        start, first, end = segments[i]
        limit = end - .001 if hold_last_sample else end
        return min(limit, first + (stream_time - start) * sample_rate) / sample_rate

    @property
    def completed(self):
        return not self.cancelled and self.consumed == self.total


class AudioSystem:
    """One persistent output stream + one persistent input stream."""

    def __init__(self, out_sr=TTS_SR, in_sr=SR, in_seconds=30):
        self.out_sr = out_sr
        self.in_sr = in_sr
        self._out_lock = threading.Lock()
        self._output = None
        self._kokoro = None
        self._tts_lock = threading.Lock()
        self.echo_route = None
        self._last_output = None
        self._out_stream = None
        self._out_device = None
        self.frames_played = 0
        self.underruns = 0  # callbacks that starved mid-request
        self.xruns = 0  # callbacks where the driver reported status != 0
        self._in_bufs = collections.deque()
        self._in_lock = threading.Lock()
        self._in_stream = None
        self._in_device = None
        self.frames_captured = 0
        self._in_max = in_sr * in_seconds
        self._in_size = 0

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
            self._fill(outdata[:, 0], timing.outputBufferDacTime, status.output_underflow)

        try:
            self._out_stream = sd.OutputStream(samplerate=self.out_sr, channels=1,
                                              dtype="float32", device=device, callback=cb)
            self._out_stream.start()
            self._out_device = self._out_stream.device if device is None else device
            return True, "output open (device %s)" % (self._out_device,)
        except Exception as e:
            self.close_output()
            return False, "output open failed: %s" % e

    def _fill(self, out, dac_time=None, underflow=False):
        out.fill(0)
        # A callback never waits for the producer or cancellation.
        if not self._out_lock.acquire(blocking=False):
            if self._output is not None:
                self.underruns += 1
            return 0
        try:
            if self._output is None:
                return 0
            request = self._output
            if underflow:
                self.underruns += 1
            first = request.consumed
            got = 0
            while request.pending and got < len(out):
                pcm = request.pending[0]
                offset = request.chunk_offset
                count = min(len(out) - got, len(pcm) - offset)
                out[got:got + count] = pcm[offset:offset + count]
                got += count
                request.chunk_offset += count
                if request.chunk_offset == len(pcm):
                    request.pending.popleft()
                    request.chunk_offset = 0
            self.frames_played += got
            if dac_time is not None and dac_time > 0:
                request.dac_segments.append((dac_time, first, first + got))
                request.dac_end = dac_time + got / self.out_sr
            request.consumed += got
            if request.consumed == request.total:
                self._output = None
            return got
        finally:
            self._out_lock.release()

    def _drain(self, n):
        """Exercise the same fill path as the real callback without a device."""
        out = np.empty(n, np.float32)
        return out, self._fill(out)

    def play_array(self, data, sr):
        """Submit one bounded PCM request and return its independent cursor."""
        a = np.asarray(data, dtype=np.float32).reshape(-1)
        if not len(a) or len(a) > MAX_SPEECH_SECONDS * sr:
            raise ValueError("PCM request must contain at most %d seconds" % MAX_SPEECH_SECONDS)
        if sr != self.out_sr:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), int(self.out_sr))
            a = resample_poly(a, self.out_sr // g, sr // g).astype(np.float32)
        a = a.copy()
        request = Playback(len(a))
        request.pending.append(a)
        with self._out_lock:
            if self._output is not None:
                raise RuntimeError("output is already playing")
            self._last_output = request
            self._output = request
        return request

    def extend_output(self, request, pcm, *, bound_pending=False):
        """Queue another prepared 24 kHz segment on the same DAC clock."""
        with self._out_lock:
            if request.cancelled or self._last_output is not request:
                return False
            limit = MAX_SPEECH_SECONDS * self.out_sr
            if bound_pending:
                if request.total - request.consumed + len(pcm) > limit:
                    return False
            elif request.total + len(pcm) > limit:
                raise ValueError("response exceeds the playback limit")
            request.pending.append(pcm)
            request.total += len(pcm)
            self._output = request
            return True

    def output_blocks_capture(self, guard=0.3):
        request = self._last_output
        if request is None:
            return False
        if not request.cancelled and not request.completed:
            return True
        stream = self._out_stream
        return bool(stream is not None and stream.active and request.dac_end is not None
                    and stream.time < request.dac_end + guard)

    def output_pos(self):
        return self.frames_played / float(self.out_sr)

    def stop_output(self):
        with self._out_lock:
            if self._last_output is not None:
                self._last_output.cancelled = True
                self._last_output.pending.clear()
            self._output = None

    def close_output(self):
        self.stop_output()
        try:
            if self._out_stream is not None:
                try:
                    self._out_stream.stop()
                finally:
                    self._out_stream.close()
        except Exception:
            pass
        self._out_stream = None
        self._last_output = None

    # ---- input ----
    def open_input(self, device=None):
        import sounddevice as sd
        if self._in_stream is not None:
            return True, "already open (device %s)" % self._in_device

        def cb(indata, frames, timing, status):
            self._capture(indata[:, 0])

        try:
            self._in_stream = sd.InputStream(samplerate=self.in_sr, channels=1,
                                             dtype="float32", device=device, callback=cb)
            self._in_stream.start()
            self._in_device = self._in_stream.device if device is None else device
            return True, "input open (device %s)" % (self._in_device,)
        except Exception as e:
            self.close_input()
            return False, "input open failed: %s" % e

    def _capture(self, samples):
        with self._in_lock:
            self._in_bufs.append(samples.copy())
            self.frames_captured += len(samples)
            self._in_size += len(samples)
            while self._in_size > self._in_max:
                self._in_size -= len(self._in_bufs.popleft())

    def capture_since(self, cursor):
        """Return bounded samples after an absolute capture cursor, plus an overrun flag."""
        with self._in_lock:
            end = self.frames_captured
            first = end - self._in_size
            skip = max(0, cursor - first)
            parts = []
            for block in self._in_bufs:
                if skip < len(block):
                    parts.append(block[skip:])
                skip = max(0, skip - len(block))
        return end, np.concatenate(parts) if parts else np.empty(0, np.float32), cursor < first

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
                try:
                    self._in_stream.stop()
                finally:
                    self._in_stream.close()
        except Exception:
            pass
        self._in_stream = None
        with self._in_lock:
            self._in_bufs.clear()
            self._in_size = 0

    def close(self):
        self.close_output()
        self.close_input()
        if self.echo_route is not None:
            self.echo_route.close()
            self.echo_route = None

    def close_synthesis(self):
        with self._tts_lock:
            if self._kokoro is not None:
                self._kokoro.close()
                self._kokoro = None

    # ---- TTS / STT (unchanged engines, explicit errors, verified output) ----
    def synthesize(self, text, out_path, voice=None, lang=None):
        from app.audio.kokoro import Kokoro

        t0 = time.perf_counter()
        if not (text or "").strip():
            return None, "tts refused: empty text"
        try:
            with self._tts_lock:
                if self._kokoro is None or self._kokoro.process.poll() is not None:
                    if self._kokoro is not None:
                        self._kokoro.close()
                    self._kokoro = Kokoro(KOKORO_DIR, KOKORO_MODEL)
                config = settings()["voice"]
                voice = voice or config["voice"]
                lang = lang or config["language"]
                self._kokoro.speak(text[:MAX_TTS_CHARACTERS], Path(out_path), voice, lang)
        except (OSError, RuntimeError) as e:
            return None, f"tts error: {e}"
        ok, detail, stats = verify_wav(out_path)
        if not ok:
            return None, "tts produced bad audio (%s) %s" % (detail, stats)
        return out_path, "kokoro/%s %.2fs %s" % (voice, time.perf_counter() - t0, stats)

    def transcribe(self, wav_path, model=None):
        try:
            segs, _ = load_transcriber(model).transcribe(str(wav_path), beam_size=1)
            return " ".join(s.text for s in segs).strip(), "faster-whisper/%s" % (model or Path(settings()["speech_recognition"]["model"]).name)
        except Exception as e:
            return None, "stt failed: %s" % e


# ---- thin wrappers (same signatures as before; now stream-backed) ----
_shared = None


def get_shared():
    global _shared
    if _shared is None:
        import atexit

        _shared = AudioSystem()
        atexit.register(_shared.close_synthesis)
        atexit.register(_shared.close)
    return _shared


def _sys():
    return get_shared()


def record_seconds(path, seconds=4.0, sr=SR):
    import soundfile as sf
    data = _sys().read_seconds(seconds)
    if not len(data):
        raise RuntimeError("microphone stream has supplied no samples")
    sf.write(str(path), data[:int(seconds * sr)], sr)
    return path


def mic_level(seconds=1.0, sr=SR):
    time.sleep(min(seconds, 1.0))
    return _sys().input_level(window=min(seconds, 1.0))


def transcribe(wav_path, model="tiny"):
    return _sys().transcribe(wav_path, model)


def synthesize(text, out_path, voice=None, lang=None):
    return _sys().synthesize(text, out_path, voice, lang)


class Player:
    """Utterance playback through the persistent output stream.

    Position and completion follow the PortAudio DAC estimates."""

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
        self.request = None
        self.dac_start_monotonic = None
        self.clock_read_uncertainty = None

    def start(self):
        stream = self.sys._out_stream
        if stream is None or not stream.active:
            raise RuntimeError("audio output stream is inactive")
        self.request = self.sys.play_array(self.data, self.sr_in)
        self.t0 = time.perf_counter()
        return self.t0

    def pos(self):
        request = self.request
        if not request.consumed:
            return None
        stream = self.sys._out_stream
        if self.dac_start_monotonic is None and request.dac_segments:
            before = time.monotonic()
            now = stream.time
            after = time.monotonic()
            self.dac_start_monotonic = (before + after) / 2 + request.dac_segments[0][0] - now
            self.clock_read_uncertainty = (after - before) / 2
        else:
            now = stream.time
        if request.dac_segments and now < request.dac_segments[0][0]:
            return None
        return request.position(now, self.sys.out_sr, hold_last_sample=True)

    def completed(self):
        request = self.request
        if not request.completed:
            return False
        if request.dac_end is None:
            return True
        return self.sys._out_stream.time >= request.dac_end

    def duration(self):
        return self.request.total / self.sys.out_sr if self.request else len(self.data) / self.sr_in

    def stop(self):
        self.sys.stop_output()
