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
import queue
import statistics
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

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
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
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
        for line in open("/proc/self/status"):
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


class Coordinator:
    def __init__(self, runs_dir=None):
        from live import audio as A
        self.A = A
        self.chat = ChatSession()
        self.vis = None
        self.audio = None  # AudioSystem, opened via ensure_audio
        self.audio_status = "closed"
        self.runs = Path(runs_dir or BASE / "runs_live")
        self.runs.mkdir(exist_ok=True)
        self.state = "boot"
        self.transcript = []
        self.stages = {}
        self.av_offsets = []
        self.dropped = 0
        self.turn_latencies = []
        self._closing = False
        self._workers = []
        self._player = None
        self._listen_thread = None
        self._frames = {}
        self._audio_t0 = None
        self._pending_play = None
        self._turn_start = None
        self._last_sil = None
        self._sil_seq = []
        self._sil_t0 = None
        self._tele = {"cpu": -1.0, "ram": -1, "vram": -1}
        self._tele_stop = threading.Event()
        self._last_idx = -1
        self._vram = 0

    def ensure_audio(self, in_device=None, out_device=None):
        """Open persistent input/output streams. Returns status string."""
        from live.audio import AudioSystem
        if self.audio is None:
            from live.audio import get_shared
            self.audio = get_shared()
        ok, msg = self.audio.open_output(out_device)
        if not ok:
            self.audio_status = msg
            LOG.error("audio output: %s", msg)
            return msg
        ok2, msg2 = self.audio.open_input(in_device)
        msg = "%s; %s" % (msg, msg2)
        self.audio_status = msg
        if not ok2:
            LOG.error("audio input: %s", msg2)
        else:
            LOG.info("audio ready: %s", msg)
        return msg

    def ensure_visual(self):
        if self.vis is None:
            t = time.perf_counter()
            from live.visual import VisualEngine
            self.vis = VisualEngine()
            self.stages["visual_load_s"] = round(time.perf_counter() - t, 2)
            self._vram = self.vis.vram_peak
            LOG.info("visual ready in %.1fs vram=%s", self.stages["visual_load_s"], self._vram)
            self._tele = {"cpu": -1.0, "ram": -1, "vram": self._vram}
            self._tele_stop = threading.Event()

            def _sample():
                while not self._tele_stop.is_set():
                    try:
                        i0, t0 = _stat()
                        time.sleep(0.2)
                        i1, t1 = _stat()
                        self._tele["cpu"] = round(100 * (1 - (i1 - i0) / max(1, t1 - t0)), 1)
                    except Exception:
                        pass
                    try:
                        for line in open("/proc/self/status"):
                            if line.startswith("VmRSS"):
                                self._tele["ram"] = round(float(line.split()[1]) / 1024)
                                break
                    except Exception:
                        pass
                    try:
                        self._tele["vram"] = self.vis.vram_peak or vram_mb()
                    except Exception:
                        pass
                    self._tele_stop.wait(1.0)

            def _stat():
                v = list(map(int, open("/proc/stat").readline().split()[1:]))
                return v[3] + v[4], sum(v)

            threading.Thread(target=_sample, daemon=True, name='tele').start()

    def _collect(self, tag, done, n_expected=0, quiet=2.0, timeout=45.0, errbox=None):
        """Per-frame assembly from the synchronous demux store. Stops when the
        request is done AND (expected count reached OR no growth for `quiet`
        seconds). Absolute `timeout` — never hang a turn; reports ok=False.
        If errbox gains an "exc" key (worker raised), bails immediately."""
        first, last_growth, last_n = None, time.perf_counter(), -1
        t0 = time.perf_counter()
        while True:
            if errbox is not None and "exc" in errbox:
                break
            with self.vis._demuxlock:
                n = len(self.vis._demux.get(tag, []))
                if n and first is None:
                    first = time.perf_counter()
            if n != last_n:
                last_n, last_growth = n, time.perf_counter()
            if done.is_set() and (n_expected and n >= n_expected
                                  or time.perf_counter() - last_growth > quiet):
                break
            if time.perf_counter() - t0 > timeout:
                break
            time.sleep(0.05)
        failed = errbox is not None and "exc" in errbox
        ok = bool(done.is_set() and (not n_expected or n >= n_expected)) and not failed
        with self.vis._demuxlock:
            got = sorted(self.vis._demux.pop(tag, []))
        return [f for _, f in got], (first or time.perf_counter()), ok

    def listen_loop(self, stop):
        import soundfile as sf
        import numpy as np
        LOG.info("listen loop started")
        p = Path("/tmp/live_silence_10.wav")
        if not p.exists():
            sf.write(str(p), np.zeros(16000, np.float32), 16000)
        n = [0]
        while not stop.is_set() and not self._closing:
            if self.state in ("listening", "thinking"):
                tag = "sil_%d" % int(time.time() * 10)
                done = threading.Event()
                err = {}
                t_chunk = time.perf_counter()

                def w():
                    try:
                        self.vis.render(p, emo="S2E", tag=tag)
                    except BaseException as e:
                        err["exc"] = e
                        LOG.error("listen render failed: %r", e)
                    finally:
                        done.set()
                th = threading.Thread(target=w, daemon=True)
                self._workers.append(th)
                th.start()
                fr, _, ok = self._collect(tag, done, n_expected=25, errbox=err)
                if not ok:
                    LOG.warning("collect-timeout tag=%s got=%d err=%s", tag, len(fr),
                                repr(err.get("exc")) if err else None)
                th.join(timeout=65)
                n[0] += 1
                if fr:
                    if self._last_sil is None:
                        LOG.info("first listening frame (chunk %d)", n[0])
                    # Whole chunk retained with its wall-clock start: the
                    # presenter walks all 25 frames in order at 25 FPS.
                    self._last_sil = fr[-1]
                    self._sil_seq = fr
                    self._sil_t0 = time.perf_counter()
                elif n[0] <= 3:
                    LOG.info("chunk %d: no frames", n[0])
                # Pace generation to the presentation clock: one 1 s chunk
                # per second of wall time. No faster-than-realtime spinning.
                sl = 1.0 - (time.perf_counter() - t_chunk)
                if sl > 0:
                    stop.wait(sl)
            else:
                time.sleep(0.05)

    def turn_text(self, text):
        m, t_all = {}, time.perf_counter()
        self._turn_start = t_all
        self.state = "thinking"
        t = time.perf_counter()
        reply = self.chat.respond(text)
        m["llm_s"] = round(time.perf_counter() - t, 3)
        self.transcript.append(("you", text))
        self.transcript.append(("her", reply))
        self.transcript = self.transcript[-200:]
        wav = self.runs / ("utt_%d.wav" % int(time.time() * 10))
        t = time.perf_counter()
        out, via = self.A.synthesize(reply, wav)
        m["tts_s"], m["tts_via"] = round(time.perf_counter() - t, 3), via
        if out is None:
            m["error"] = via
            msg = "tts failed, no speech this turn: %s" % via
            self.transcript.append(("sys", msg))
            LOG.error("%s", msg)
            self.state = "listening"
            return m
        done = threading.Event()
        err = {}

        def worker():
            try:
                self.vis.render(out, emo="S2E", tag="utt")
            except BaseException as e:
                err["exc"] = e
                LOG.error("turn render failed: %r", e)
            finally:
                done.set()
        th = threading.Thread(target=worker, daemon=True)
        self._workers.append(th)
        th.start()
        t = time.perf_counter()
        try:
            n_exp = self.A.expected_video_frames(out)
        except Exception as e:
            LOG.warning("expected-frames probe failed: %r", e)
            n_exp = 0
        frames, first_arrival, ok = self._collect("utt", done, n_expected=n_exp, errbox=err)
        m["render_ttff_s"] = round(first_arrival - t, 3)
        th.join(timeout=65)
        if "exc" in err:
            m["error"] = "render exception: %r" % err["exc"]
            msg = "turn failed: %s" % m["error"]
            self.transcript.append(("sys", msg))
            LOG.error("%s", msg)
            self.state = "listening"
            return m
        if not ok:
            m["collect_timeout"] = True
        if not frames:
            m["error"] = "no frames rendered"
            msg = "render failed for this turn (collect_timeout=%s)" % m.get("collect_timeout", False)
            self.transcript.append(("sys", msg))
            LOG.error("%s", msg)
            self.state = "listening"
            return m
        m["frames"] = len(frames)
        m["render_wall_s"] = round(time.perf_counter() - t, 3)
        self._frames["utt"] = frames
        self._pending_play = out
        m["turn_s"] = round(time.perf_counter() - t_all, 3)
        return m

    def shutdown(self, timeout=30.0):
        """Orderly teardown: no new work, stop audio, join workers, THEN exit.
        Never tear down the interpreter with a worker inside a CUDA call
        (that path ends in std::terminate -> SIGABRT; backtrace on file)."""
        self._closing = True
        try:
            self._tele_stop.set()
        except Exception:
            pass
        try:
            if self.audio is not None:
                self.audio.stop_output()
        except Exception:
            pass
        for w in list(self._workers):
            w.join(timeout=max(0.1, timeout / max(1, len(self._workers))))
        if self._listen_thread is not None:
            self._listen_thread.join(timeout=5)
        return True

    def start_playback(self):
        if self.audio is None:
            return None
        self.audio.stop_output()
        wavs = sorted(self.runs.glob("utt_*.wav"))
        try:
            player = self.A.Player(wavs[-1], system=self.audio)
        except Exception as e:
            msg = "playback refused: %s" % e
            self.transcript.append(("sys", msg))
            LOG.error("%s", msg)
            self.state = "listening"
            return None
        self._player = player
        self._audio_t0 = player.start()
        self._audio_dur = player.duration()
        self._last_idx = -1
        self.state = "speaking"
        return self._audio_t0

    def current_frame(self):
        if self.state == "speaking" and self._player is not None:
            el = self._player.pos()  # stream-counted frames, not wall clock
            i = int(el * 25)
            fr = self._frames.get("utt", [])
            if i < len(fr):
                if self._last_idx >= 0 and i > self._last_idx + 1:
                    self.dropped += i - self._last_idx - 1
                self._last_idx = i
                off = el - (i / 25.0)
                self.av_offsets.append(off)
                if not self.turn_latencies and self._turn_start:
                    self.turn_latencies.append(round(time.perf_counter() - self._turn_start, 3))
                return fr[i], "speaking", off
            self.state = "listening"
            return (fr[-1] if fr else self._last_sil), "speaking-tail", 0.0
        seq = self._sil_seq
        if not seq:
            return None, self.state, 0.0
        el = time.perf_counter() - (self._sil_t0 or time.perf_counter())
        i = min(int(el * 25), len(seq) - 1)
        if self._last_idx >= 0 and i > self._last_idx + 1:
            self.dropped += i - self._last_idx - 1
        self._last_idx = i
        return seq[i], self.state, 0.0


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
    stop = threading.Event()
    th = threading.Thread(target=co.listen_loop, args=(stop,), daemon=True)
    co.state = "listening"
    th.start()
    m = co.turn_text(text)
    print(__import__("json").dumps(m, indent=2))
    stop.set()
    if "error" in m:
        return 1
    fr = co._frames.get("utt", [])
    if not fr:
        print("no frames rendered")
        return 1
    vw = cv2.VideoWriter(str(co.runs / "_v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         25, (fr[0].shape[1], fr[0].shape[0]))
    for f in fr:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    wavs = sorted(co.runs.glob("utt_*.wav"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(co.runs / "_v.mp4"),
                    "-i", str(wavs[-1]), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(co.runs / "scripted_turn.mp4")], check=True)
    (co.runs / "_v.mp4").unlink()
    strip = np.hstack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), (200, 200))
                       for f in fr[::max(1, len(fr) // 6)][:6]])
    cv2.imwrite(str(co.runs / "scripted_strip.png"), strip)
    print("review:", co.runs / "scripted_turn.mp4")
    co.shutdown(timeout=30.0)
    stop.set()
    return 0


def main_ui():
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QLineEdit,
                                   QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget)
    import cv2
    app = QApplication(sys.argv)
    co = Coordinator()
    refs = {}

    class MainWin(QMainWindow):
        def closeEvent(self, e):
            t = refs.get("timer")
            if t is not None:
                t.stop()
            LOG.info("window closed by user")
            co.shutdown(timeout=30.0)
            e.accept()

        def keyPressEvent(self, e):
            k = refs.get("keys")
            if k is not None:
                k(e)
            else:
                super().keyPressEvent(e)

    win = MainWin()
    win.setWindowTitle("Her — live (P=clean)")
    img = QLabel("warming up — loading model…", alignment=Qt.AlignmentFlag.AlignCenter)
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
    mic = QPushButton("🎤 Mic 4s")
    side.addWidget(mic)
    state = QLabel("state: starting…")
    tele = QLabel("telemetry…")
    tele.setWordWrap(True)
    side.addWidget(state)
    side.addWidget(tele)
    side.addWidget(QLabel("P = her only • ESC exits"))
    lay = QHBoxLayout()
    lay.addWidget(img, stretch=3)
    lay.addWidget(sidew)
    c = QWidget()
    c.setLayout(lay)
    win.setCentralWidget(c)
    shown = {"n": 0}

    def do_text(text):
        if not text.strip() or co._closing:
            return

        def worker():
            m = co.turn_text(text)
            if "error" in m:
                msg = "turn failed: %s" % m["error"]
                LOG.error("%s", msg)
                # surfaced via transcript (synced to UI by tick)
        th = threading.Thread(target=worker, daemon=True)
        co._workers.append(th)
        th.start()

    def do_mic():
        def worker():
            co.state = "thinking"
            import tempfile
            p = Path(tempfile.gettempdir()) / "live_mic.wav"
            try:
                co.A.record_seconds(p, 4.0)
                text, via = co.A.transcribe(p)
                co.transcript.append(("sys", "heard via %s" % via))
                if text:
                    co.turn_text(text)
                else:
                    co.state = "listening"
            except Exception as e:
                co.transcript.append(("sys", "mic error: %s" % e))
                co.state = "listening"
        th = threading.Thread(target=worker, daemon=True)
        co._workers.append(th)
        th.start()

    send.clicked.connect(lambda: (do_text(entry.text()), entry.clear()))
    entry.returnPressed.connect(lambda: (do_text(entry.text()), entry.clear()))
    mic.clicked.connect(do_mic)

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
        n0 = co.audio.frames_played
        co.audio.play_array(tone, sr)
        co.transcript.append(("sys", "speaker test: 440 Hz tone queued"))
        LOG.info("speaker test queued")
        QTimer.singleShot(1200, lambda: co.transcript.append(
            ("sys", "speaker test: played %d frames" % (co.audio.frames_played - n0))))

    testmic.clicked.connect(on_test_mic)
    testspk.clicked.connect(on_test_speaker)

    timer = QTimer(win)
    timer.setInterval(40)

    def tick():
        if tick.n == 0:
            LOG.info("first UI tick")
        tick.n += 1
        while shown["n"] < len(co.transcript):
            who, text = co.transcript[shown["n"]]
            hist.append("<b>%s:</b> %s" % (who, text))
            shown["n"] += 1
        if co._pending_play is not None:
            co.start_playback()
            co._pending_play = None
        fr, mode, off = co.current_frame()
        if fr is not None:
            h, w, _ = fr.shape
            pm = QPixmap.fromImage(QImage(fr.data, w, h, 3 * w,
                                          QImage.Format.Format_RGB888).copy())
            img.setPixmap(pm.scaled(img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation))
            if not tick.displayed:
                tick.displayed = True
                LOG.info("first frame presented on screen, mode=%s", mode)
        state.setText("state: %s" % mode)
        offs = co.av_offsets[-50:]
        t = co._tele
        tele.setText("cpu %.1f%% • ram %dMB • vram %dMB • A/V %.3fs • drop %d • turn %s" % (
            t["cpu"], t["ram"], t["vram"],
            (statistics.mean(offs) if offs else 0.0),
            co.dropped + (co.vis.dropped if co.vis else 0),
            (co.turn_latencies[-1] if co.turn_latencies else "—")))

    timer.timeout.connect(tick)
    tick.n = 0
    tick.shown = False
    tick.displayed = False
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

    refs["keys"] = keys
    win.resize(1100, 640)
    win.show()
    LOG.info("window shown; loading heavy systems in background")

    stop = threading.Event()
    co._stop = stop

    def boot():
        co.ensure_audio()
        refresh_devices()
        co.ensure_visual()
        co.state = "listening"
        th = threading.Thread(target=co.listen_loop, args=(stop,), daemon=True)
        co._listen_thread = th
        th.start()
        LOG.info("boot complete: audio=%s", co.audio_status)

    threading.Thread(target=boot, daemon=True).start()
    rc = app.exec()
    co.shutdown(timeout=15.0)
    stop.set()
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
