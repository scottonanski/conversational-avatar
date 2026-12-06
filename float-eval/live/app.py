#!/usr/bin/env python3
"""live/app.py — minimal interactive conversational avatar.

Chat (echo/openai_compat) + Visual (resident FLOAT Fast, persistent motion
state across speaking/listening/thinking) + Audio (mic, faster-whisper,
Kokoro bf_emma, clocked A/V playback). One continuous visual timeline.

Usage:
  ff/bin/python live/app.py --selftest            # no models, exit 0/1
  ff/bin/python live/app.py --check-mic           # devices + capture level
  ff/bin/python live/app.py --scripted-turn "..." # headless E2E -> review mp4
  ff/bin/python live/app.py                       # full window
"""
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import logging
import os
os.environ.setdefault("FLOAT_LOG_LEVEL", "WARNING")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore")

LOG = logging.getLogger("her")
if not LOG.handlers:
    _fh = logging.FileHandler("/tmp/her.log")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    LOG.addHandler(_fh)
    LOG.setLevel(logging.INFO)
LOG.info("=== app start ===")

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "fast-float"))

from live.chat import ChatSession  # noqa: E402


def cpu_pct():
    def rd():
        with open("/proc/stat") as stat:
            v = list(map(int, stat.readline().split()[1:]))
        return v[3] + v[4], sum(v)
    try:
        i0, t0 = rd()
        time.sleep(0.2)
        i1, t1 = rd()
        return round(100 * (1 - (i1 - i0) / max(1, t1 - t0)), 1)
    except Exception:
        return -1.0


def rss_mb():
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS"):
                    return round(float(line.split()[1]) / 1024)
    except Exception:
        pass
    return -1


def vram_mb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=5).stdout.strip()
        return int(o.split()[0])
    except Exception:
        return -1


@dataclass
class Turn:
    files: TemporaryDirectory
    start: float = field(default_factory=time.perf_counter)
    id: str = field(default_factory=lambda: uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)
    text: str = ""
    reply: str = ""
    wav: Path | None = None
    frames: list = field(default_factory=list)
    player: object = None
    presented: bool = False
    motion_track: object = None
    idle_bridge_frame: object = None


class Coordinator:
    def __init__(self, runs_dir=None, hands_free=True):
        from live import audio as A
        self.A = A
        self.chat = ChatSession()
        self.vis = None
        self.audio = None
        self.audio_status = "closed"
        self.runs = Path(runs_dir or BASE / "runs_live")
        self.runs.mkdir(exist_ok=True)
        self.state = "boot"
        self.transcript = deque(maxlen=200)
        self.dropped = 0
        self.turn_latencies = deque(maxlen=200)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._idle_cancel = None
        self._turn = None
        self._turn_worker = None
        self._engine_worker = None
        self._tele_worker = None
        self._voice_worker = None
        self.hands_free = hands_free
        self.voice_provisional = False
        self._capture_resume = 0.0
        self._sil_seq = []
        self._clock_start = time.monotonic()
        self._idle_slot = 0
        self._idle_track = None
        self._idle_next = None
        self._candidate = None
        self._painted = None
        self._tele = {"cpu": -1.0, "ram": -1, "vram": -1}
        self._last_idx = -1

    def ensure_audio(self, in_device=None, out_device=None):
        self.audio = self.A.get_shared()
        output_ok, output = self.audio.open_output(out_device)
        input_ok, capture = self.audio.open_input(in_device)
        self.audio_status = "%s; %s" % (output, capture)
        LOG.log(logging.INFO if output_ok and input_ok else logging.WARNING,
                "audio devices: %s", self.audio_status)
        return self.audio_status

    def ensure_visual(self):
        if self.vis is None:
            from live.visual import VisualEngine
            self.vis = VisualEngine()

    def start(self):
        def boot_and_listen():
            try:
                self.ensure_audio()
                if self._stop.is_set():
                    return
                self.ensure_visual()
                with self._lock:
                    if self._stop.is_set():
                        return
                    self.state = "listening"
                LOG.info("boot complete: audio=%s", self.audio_status)
                self.listen_loop(self._stop)
            except Exception as exc:
                LOG.exception("avatar startup or listening failed")
                with self._lock:
                    if not self._stop.is_set():
                        self.state = "error"
                        self.transcript.append(("sys", str(exc)))

        def sample():
            while not self._stop.is_set():
                self._tele = {"cpu": cpu_pct(), "ram": rss_mb(),
                              "vram": (self.vis.vram_peak if self.vis else 0) or vram_mb()}
                self._stop.wait(1)

        self._engine_worker = threading.Thread(target=boot_and_listen, name="avatar-engine")
        self._tele_worker = threading.Thread(target=sample, name="avatar-telemetry")
        self._engine_worker.start()
        self._tele_worker.start()
        self._voice_worker = threading.Thread(target=self._listen_for_voice, name="avatar-voice")
        self._voice_worker.start()

    def _auto_capture_allowed(self):
        return (self.hands_free and self.state == "listening" and self.audio is not None
                and time.monotonic() >= self._capture_resume
                and not self.audio.output_blocks_capture())

    def _listen_for_voice(self):
        from live.voice import VoiceActivity

        detector = None
        cursor = 0
        blocked = True
        try:
            while not self._stop.wait(0.025):
                with self._lock:
                    allowed = self._auto_capture_allowed()
                    audio = self.audio
                if audio is None:
                    continue
                if not allowed or blocked:
                    cursor = audio.frames_captured
                    if not blocked and detector is not None:
                        detector.reset()
                    self.voice_provisional = False
                    blocked = not allowed
                    continue
                if detector is None:
                    detector = VoiceActivity()
                    cursor = audio.frames_captured
                cursor, pcm, overrun = audio.capture_since(cursor)
                if overrun:
                    detector.reset()
                    self.voice_provisional = False
                    continue
                utterance = detector.feed(pcm) if len(pcm) else None
                self.voice_provisional = detector.provisional
                if utterance is not None:
                    with self._lock:
                        if self._auto_capture_allowed() and self.submit_turn(capture=utterance):
                            LOG.info("automatic microphone utterance: %d samples", len(utterance))
        except Exception:
            LOG.exception("automatic microphone detection stopped")
            with self._lock:
                self.hands_free = False
                self.voice_provisional = False
                self.transcript.append(("sys", "Automatic speech detection failed."))

    def _session_slot(self):
        return int((time.monotonic() - self._clock_start) * 25)

    def _painted_carry(self):
        if self._painted is None:
            return None
        _, track, index = self._painted
        return track.at(index) if track is not None else None

    def mark_painted(self, candidate):
        with self._lock:
            if candidate is not None:
                self._painted = candidate

    def _reset_idle(self):
        if self._idle_cancel is not None:
            self._idle_cancel.set()
        self._sil_seq = []
        self._idle_track = None
        self._idle_next = None

    def _hold_painted(self):
        self._candidate = self._painted
        return self._painted[0] if self._painted is not None else None

    def listen_loop(self, stop):
        import soundfile as sf
        import numpy as np

        with TemporaryDirectory() as directory:
            wav = Path(directory) / "listening.wav"
            sf.write(wav, np.zeros(16000, np.float32), 16000)
            while not (stop.is_set() or self._stop.is_set()):
                with self._lock:
                    if self.state in ("listening", "thinking") and self._idle_next is None:
                        cancel = self._idle_cancel = threading.Event()
                        if self._idle_track is not None:
                            carry = self._idle_track.at(len(self._sil_seq) - 1)
                        else:
                            carry = self._painted_carry()
                    else:
                        cancel = None
                if cancel is None:
                    stop.wait(0.01)
                    continue
                try:
                    frames, _, _, track = self.vis.render_frames(
                        wav, limit=25, cancel=cancel, carry=carry, track_motion=True)
                    if len(frames) != 25:
                        raise RuntimeError("listening render returned %d frames" % len(frames))
                    with self._lock:
                        if not cancel.is_set() and not stop.is_set():
                            self._idle_next = (frames, track)
                except CancelledError:
                    pass
                except Exception:
                    LOG.exception("listening render failed")
                    stop.wait(0.25)
                finally:
                    with self._lock:
                        self._idle_cancel = None

    def _begin_turn(self):
        if (self._stop.is_set() or self.state != "listening" or self._turn is not None
                or (self._turn_worker is not None and self._turn_worker.is_alive())):
            return None
        self._turn = Turn(TemporaryDirectory(prefix="turn_", dir=self.runs))
        self.state = "thinking"
        return self._turn

    def submit_turn(self, text=None, *, capture=None):
        with self._lock:
            turn = self._begin_turn()
            if turn is None:
                return False
            self._turn_worker = threading.Thread(target=self._prepare_turn, args=(turn, text, capture),
                                                 name="avatar-turn")
            self._turn_worker.start()
            return True

    def turn_text(self, text):
        """Synchronous preparation for the scripted diagnostic."""
        with self._lock:
            turn = self._begin_turn()
            if turn is None:
                return {"error": "avatar is busy"}
            self._turn_worker = threading.current_thread()
        try:
            return self._prepare_turn(turn, text)
        finally:
            with self._lock:
                if self._turn_worker is threading.current_thread():
                    self._turn_worker = None

    def _require_active(self, turn):
        if self._turn is not turn or turn.cancel.is_set() or self._stop.is_set():
            raise CancelledError()

    def _prepare_turn(self, turn, text, capture=None):
        metrics = {"turn_id": turn.id}
        try:
            if text is None:
                with TemporaryDirectory() as directory:
                    mic = Path(directory) / "mic.wav"
                    if capture is None:
                        self.A.record_seconds(mic, 4.0)
                    else:
                        import soundfile as sf
                        sf.write(mic, capture, self.audio.in_sr)
                    with self._lock:
                        self._require_active(turn)
                    text, via = self.A.transcribe(mic)
                    if not text:
                        raise RuntimeError("microphone: %s" % via)
            with self._lock:
                self._require_active(turn)
                turn.text = text
                self.transcript.append(("you", text))
            started = time.perf_counter()
            reply = self.chat.generate(text)
            metrics["llm_s"] = round(time.perf_counter() - started, 3)
            with self._lock:
                self._require_active(turn)
                turn.reply = reply
            started = time.perf_counter()
            wav, via = self.A.synthesize(reply, Path(turn.files.name) / "speech.wav")
            metrics.update(tts_s=round(time.perf_counter() - started, 3), tts_via=via)
            if wav is None:
                raise RuntimeError(via)
            import soundfile as sf
            info = sf.info(wav)
            if info.frames > self.A.MAX_SPEECH_SECONDS * info.samplerate:
                raise RuntimeError("speech exceeds the %d-second playback limit" %
                                   self.A.MAX_SPEECH_SECONDS)
            expected = self.A.expected_video_frames(wav)
            with self._lock:
                self._require_active(turn)
                if self._idle_cancel is not None:
                    self._idle_cancel.set()
                self._idle_next = None
                # Allow the current idle interval to finish while speech renders.
                # The bridge tail must be painted before its successor can play.
                if self._idle_track is not None:
                    turn.idle_bridge_frame = self._sil_seq[-1]
                    carry = self._idle_track.at(len(self._sil_seq) - 1)
                else:
                    carry = self._painted_carry()
                self.state = "rendering"
            frames, first, wall, track = self.vis.render_frames(
                wav, limit=expected, cancel=turn.cancel, carry=carry, track_motion=True)
            if not frames or len(frames) != expected:
                raise RuntimeError("rendered %d frames, expected %d" % (len(frames), expected))
            with self._lock:
                self._require_active(turn)
                turn.wav, turn.frames, turn.motion_track = wav, frames, track
                self.state = "ready"
            metrics.update(render_ttff_s=round(first, 3), render_wall_s=round(wall, 3),
                           frames=len(frames), turn_s=round(time.perf_counter() - turn.start, 3))
        except CancelledError:
            metrics["error"] = "turn cancelled"
        except Exception as exc:
            metrics["error"] = str(exc)
            with self._lock:
                if self._turn is turn:
                    self._turn = None
                    turn.files.cleanup()
                    self.state = "listening"
                    self.transcript.append(("sys", "turn failed: %s" % exc))
                    LOG.exception("turn %s failed", turn.id)
        finally:
            with self._lock:
                if self._turn is not turn:
                    turn.files.cleanup()
        return metrics

    def cancel_turn(self):
        with self._lock:
            turn = self._turn
            if turn is None:
                return
            turn.cancel.set()
            if turn.player is not None:
                self._capture_resume = time.monotonic() + 0.3
                turn.player.stop()
            if self.state in ("speaking", "rendering", "ready"):
                self._reset_idle()
            if turn.player is not None:
                self.chat.complete(turn.text, turn.reply, interrupted=True)
            self._turn = None
            if turn.wav is not None:
                turn.files.cleanup()
            self._last_idx = -1
            self.state = "listening"

    def shutdown(self, timeout=30.0):
        with self._lock:
            self._stop.set()
            self.cancel_turn()
            if self._idle_cancel is not None:
                self._idle_cancel.set()
            self.state = "closing"
        deadline = time.monotonic() + timeout
        for worker in (self._turn_worker, self._engine_worker, self._tele_worker, self._voice_worker):
            if worker is not None and worker is not threading.current_thread():
                worker.join(max(0, deadline - time.monotonic()))
        if any(w is not None and w is not threading.current_thread() and w.is_alive()
               for w in (self._turn_worker, self._engine_worker, self._tele_worker, self._voice_worker)):
            return False
        if self.audio is not None:
            self.audio.close()
        self.vis = None
        return True

    def start_playback(self, *, wait_for_paint=False):
        with self._lock:
            if self.state != "ready" or self._turn is None:
                return
            turn = self._turn
            if (wait_for_paint and turn.idle_bridge_frame is not None
                    and (self._painted is None or self._painted[0] is not turn.idle_bridge_frame)):
                return
            self._reset_idle()
            try:
                if self.audio is None:
                    raise RuntimeError("audio output unavailable")
                turn.player = self.A.Player(turn.wav, system=self.audio)
                turn.player.start()
            except Exception as exc:
                self._turn = None
                turn.files.cleanup()
                self.state = "listening"
                self.transcript.append(("sys", "playback refused: %s" % exc))
                LOG.exception("turn %s playback failed", turn.id)
                return
            self.transcript.append(("her", turn.reply))
            self._last_idx = -1
            self.state = "speaking"

    def mark_presented(self):
        with self._lock:
            turn = self._turn
            if self.state == "speaking" and turn is not None and not turn.presented:
                turn.presented = True
                elapsed = round(time.perf_counter() - turn.start, 3)
                self.turn_latencies.append(elapsed)
                LOG.info("turn %s first speaking pixmap submitted after %.3fs", turn.id, elapsed)
                anchor = turn.player.dac_start_monotonic
                if anchor is not None:
                    LOG.info("turn %s first DAC sample at session %.6fs, clock read ±%.3fms",
                             turn.id, anchor - self._clock_start,
                             turn.player.clock_read_uncertainty * 1000)

    def current_frame(self):
        with self._lock:
            turn = self._turn
            if self.state == "speaking" and turn is not None:
                stream = self.audio._out_stream
                if stream is None or not stream.active:
                    self.cancel_turn()
                    self.transcript.append(("sys", "audio output stopped during playback"))
                elif time.perf_counter() - turn.player.t0 > turn.player.duration() + 5:
                    self.cancel_turn()
                    self.transcript.append(("sys", "audio output stalled during playback"))
                elif turn.player.completed():
                    self.chat.complete(turn.text, turn.reply)
                    self.dropped += len(turn.frames) - 1 - self._last_idx
                    self._turn = None
                    turn.files.cleanup()
                    self._capture_resume = time.monotonic() + 0.3
                    self.state = "listening"
                    self._last_idx = -1
                    return self._hold_painted(), "speaking-tail", 0.0
                else:
                    position = turn.player.pos()
                    if position is None:
                        return self._hold_painted(), "starting speech", 0.0
                    i = min(int(position * 25), len(turn.frames) - 1)
                    if i > self._last_idx + 1:
                        self.dropped += i - self._last_idx - 1
                    self._last_idx = i
                    frame = turn.frames[i]
                    self._candidate = (frame, turn.motion_track, i)
                    return frame, "speaking", position
            if self.state in ("listening", "thinking", "rendering", "ready"):
                slot = self._session_slot()
                boundary = self._idle_slot + len(self._sil_seq)
                if self._idle_next is not None and (not self._sil_seq or slot >= boundary):
                    starting = not self._sil_seq
                    self._sil_seq, self._idle_track = self._idle_next
                    self._idle_next = None
                    # Keep contiguous batches on their existing slot grid. After a
                    # genuine gap, start from the next available presentation slot.
                    self._idle_slot = slot if starting or slot > boundary else boundary
                if self._sil_seq:
                    i = min(slot - self._idle_slot, len(self._sil_seq) - 1)
                    frame = self._sil_seq[i]
                    self._candidate = (frame, self._idle_track, i)
                    return frame, self.state, 0.0
            return self._hold_painted(), self.state, 0.0


def selftest():
    ok = True

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail) if detail else ""))
        return bool(cond)
    c = ChatSession(backend="echo")
    ok &= check("chat-reply", "hello" in c.respond("hello"), c.history[-1]["content"][:60])
    ok &= check("chat-history", len(c.history) == 3, len(c.history))
    ok &= check("cpu-probe", cpu_pct() >= 0, cpu_pct())
    ok &= check("rss-probe", rss_mb() > 0, rss_mb())
    print("SELFTEST " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


def check_mic():
    import sounddevice as sd
    from live import audio as A
    print("devices:")
    print(sd.query_devices())
    print("mic mean level (1 s):", round(A.mic_level(1.0), 5))
    return 0


def scripted_turn(text):
    import cv2
    import numpy as np
    co = Coordinator()
    co.ensure_visual()
    co.state = "listening"
    try:
        metrics = co.turn_text(text)
        print(__import__("json").dumps(metrics, indent=2))
        if "error" in metrics:
            return 1
        turn = co._turn
        frames = turn.frames
        with TemporaryDirectory() as directory:
            video = str(Path(directory) / "video.mp4")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"),
                                     25, (frames[0].shape[1], frames[0].shape[0]))
            try:
                if not writer.isOpened():
                    raise RuntimeError("could not create scripted video")
                for frame in frames:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video,
                            "-i", str(turn.wav), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", str(co.runs / "scripted_turn.mp4")],
                           check=True)
        strip = np.hstack([cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (200, 200))
                          for frame in frames[::max(1, len(frames) // 6)][:6]])
        cv2.imwrite(str(co.runs / "scripted_strip.png"), strip)
        print("review:", co.runs / "scripted_turn.mp4")
        return 0
    finally:
        co.shutdown()


def main_ui():
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit,
                                   QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget)
    import cv2
    from live.presentation import Profile
    app = QApplication(sys.argv)
    co = Coordinator()
    refs = {}
    co.presentation_profile = profile = Profile()

    class FaceLabel(QLabel):
        candidate = None
        def paintEvent(self, event):
            start = profile.now()
            super().paintEvent(event)
            co.mark_painted(self.candidate)
            if co.state == "speaking" and self.candidate is not None:
                profile.record("widget_paint", start)
                turn = co._turn
                if profile.enabled and self.candidate[1] is turn.motion_track:
                    profile.paint(self.candidate[2], turn.player.pos())

    class MainWin(QMainWindow):
        def closeEvent(self, e):
            if not co.shutdown(timeout=0.05):
                e.ignore()
                QTimer.singleShot(150, self.close)
                return
            refs["timer"].stop()
            LOG.info("window closed by user")
            e.accept()

        def keyPressEvent(self, e):
            k = refs.get("keys")
            if k is not None:
                k(e)
            else:
                super().keyPressEvent(e)

    win = MainWin()
    win.setWindowTitle("Her — live (P=clean)")
    img = FaceLabel("warming up — loading model…", alignment=Qt.AlignmentFlag.AlignCenter)
    img.setObjectName("avatar-face")
    img.setMinimumSize(480, 480)
    img.setStyleSheet("background:black;color:#888;font-size:18px;")
    side = QVBoxLayout()
    sidew = QWidget()
    sidew.setLayout(side)
    sidew.setMaximumWidth(380)
    hist = QTextEdit(readOnly=True)
    side.addWidget(hist, stretch=3)
    row = QHBoxLayout()
    entry = QLineEdit()
    entry.setPlaceholderText("Type to her… (Enter sends)")
    send = QPushButton("Send")
    row.addWidget(entry, stretch=3)
    row.addWidget(send)
    side.addLayout(row)
    audrow = QHBoxLayout()
    mic_sel = QComboBox()
    spk_sel = QComboBox()
    mic_sel.addItem("mic: default", -1)
    spk_sel.addItem("speaker: default", -1)
    audrow.addWidget(mic_sel, stretch=2)
    audrow.addWidget(spk_sel, stretch=2)
    side.addLayout(audrow)
    testrow = QHBoxLayout()
    testmic = QPushButton("Test mic")
    testspk = QPushButton("Test speaker")
    testrow.addWidget(testmic)
    testrow.addWidget(testspk)
    side.addLayout(testrow)
    hands_free = QCheckBox("Hands-free microphone (trial)")
    hands_free.setChecked(co.hands_free)
    hands_free.toggled.connect(lambda enabled: setattr(co, "hands_free", enabled))
    side.addWidget(hands_free)
    mic = QPushButton("Diagnostic microphone (4 s)")
    side.addWidget(mic)
    state = QLabel("state: starting…")
    tele = QLabel("telemetry…")
    tele.setWordWrap(True)
    side.addWidget(state)
    side.addWidget(tele)
    side.addWidget(QLabel("P = her only • ESC exits fullscreen or cancels turn"))
    lay = QHBoxLayout()
    lay.addWidget(img, stretch=3)
    lay.addWidget(sidew)
    c = QWidget()
    c.setLayout(lay)
    win.setCentralWidget(c)
    shown = ()
    devices_refreshed = False

    def do_text():
        text = entry.text().strip()
        if text and co.submit_turn(text):
            entry.clear()

    send.clicked.connect(do_text)
    entry.returnPressed.connect(do_text)
    mic.clicked.connect(lambda: co.submit_turn())

    def refresh_devices():
        try:
            ins, outs = co.audio.devices() if co.audio else ([], [])
        except Exception:
            ins, outs = [], []
        cur_m, cur_s = mic_sel.currentData(), spk_sel.currentData()
        mic_sel.clear()
        spk_sel.clear()
        mic_sel.addItem("mic: default", -1)
        spk_sel.addItem("speaker: default", -1)
        for i, label in ins:
            mic_sel.addItem(label, i)
        for i, label in outs:
            spk_sel.addItem(label, i)
        for box, cur in ((mic_sel, cur_m), (spk_sel, cur_s)):
            idx = box.findData(cur) if cur is not None else -1
            box.setCurrentIndex(max(0, idx))
        return ins, outs

    def on_test_mic():
        if co.audio is None:
            co.transcript.append(("sys", "audio not ready yet"))
            return
        lvl = co.audio.input_level(1.0)
        msg = "mic level %.4f (device %s)" % (lvl, co.audio._in_device)
        co.transcript.append(("sys", msg))
        LOG.info("%s", msg)

    def on_test_speaker():
        if co.audio is None:
            co.transcript.append(("sys", "audio not ready yet"))
            return
        import numpy as np
        sr = co.audio.out_sr
        t = np.arange(int(sr * 0.5)) / sr
        tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        try:
            with co._lock:
                if co.state != "listening":
                    return
                playback = co.audio.play_array(tone, sr)
        except RuntimeError as exc:
            co.transcript.append(("sys", "speaker test: %s" % exc))
            return
        co.transcript.append(("sys", "speaker test: 440 Hz tone queued"))
        LOG.info("speaker test queued")
        QTimer.singleShot(1200, lambda: co.transcript.append(
            ("sys", "speaker test: played %d frames" % playback.consumed)))

    testmic.clicked.connect(on_test_mic)
    testspk.clicked.connect(on_test_speaker)

    timer = QTimer(win)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(8)
    last_frame = last_size = last_status = None

    def tick():
        nonlocal shown, devices_refreshed, last_frame, last_size, last_status
        if not devices_refreshed and co.audio_status != "closed":
            refresh_devices()
            devices_refreshed = True
        with co._lock:
            messages = tuple(co.transcript)
        if messages != shown:
            hist.setHtml("<br>".join(f"<b>{who}:</b> {escape(text)}" for who, text in messages))
            hist.verticalScrollBar().setValue(hist.verticalScrollBar().maximum())
            shown = messages
        co.start_playback(wait_for_paint=img.isVisible() and not win.isMinimized())
        frame, mode, _ = co.current_frame()
        if mode == "speaking":
            profile.tick(co._last_idx, co._turn.player.request.consumed)
        size = img.size()
        if frame is not None and (frame is not last_frame or size != last_size):
            last_frame, last_size = frame, size
            h, w, _ = frame.shape
            start = profile.now()
            image = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            if mode == "speaking":
                start = profile.record("qimage_wrap", start)
            image = image.copy()
            if mode == "speaking":
                start = profile.record("qimage_copy", start)
            pixmap = QPixmap.fromImage(image)
            if mode == "speaking":
                start = profile.record("pixmap_conversion", start)
            pixmap = pixmap.scaled(img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
            if mode == "speaking":
                start = profile.record("smooth_scale", start)
            img.candidate = co._candidate
            img.setPixmap(pixmap)
            if mode == "speaking":
                profile.record("widget_submit", start)
                if profile.enabled:
                    profile.submitted(co._last_idx, co._turn.player.pos())
                co.mark_presented()
        availability = co.state == "listening"
        label = "detecting speech" if availability and co.voice_provisional else mode
        status = (availability, label, co._tele, co.dropped,
                  co.turn_latencies[-1] if co.turn_latencies else None)
        if status != last_status:
            last_status = status
            for control in (send, mic, testspk):
                control.setEnabled(availability)
            state.setText("state: %s" % label)
            t = co._tele
            tele.setText("cpu %.1f%% • ram %dMB • vram %dMB • skip %d • GUI onset %s" % (
                t["cpu"], t["ram"], t["vram"], co.dropped,
                (f"{status[-1]:.3f}s" if status[-1] is not None else "—")))

    timer.timeout.connect(tick)
    timer.start()
    refs["timer"] = timer
    LOG.info("ui shown, event loop starting")

    def keys(e):  # installed as MainWin.keyPressEvent below (real override, not instance attr)
        if e.key() == Qt.Key.Key_P:
            sidew.hide()
            win.showFullScreen()
        elif e.key() == Qt.Key.Key_Escape and not sidew.isVisible():
            win.showNormal()
            sidew.show()
        elif e.key() == Qt.Key.Key_Escape:
            co.cancel_turn()

    refs["keys"] = keys
    win.resize(1100, 640)
    win.show()
    LOG.info("window shown; loading heavy systems in background")

    co.start()
    rc = app.exec()
    co.shutdown()
    sys.exit(rc)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    elif "--check-mic" in sys.argv:
        sys.exit(check_mic())
    elif "--scripted-turn" in sys.argv:
        i = sys.argv.index("--scripted-turn")
        sys.exit(scripted_turn(sys.argv[i + 1] if i + 1 < len(sys.argv) else "Hello there"))
    else:
        main_ui()
