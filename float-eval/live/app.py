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
        self._last_idx = -1
        self._vram = 0

    def ensure_visual(self):
        if self.vis is None:
            t = time.perf_counter()
            from live.visual import VisualEngine
            self.vis = VisualEngine()
            self.stages["visual_load_s"] = round(time.perf_counter() - t, 2)
            self._vram = self.vis.vram_peak
            LOG.info("visual ready in %.1fs vram=%s", self.stages["visual_load_s"], self._vram)

    def _collect(self, tag, done, n_expected=0, quiet=2.0, timeout=45.0):
        """Per-frame assembly from the synchronous demux store. Stops when the
        request is done AND (expected count reached OR no growth for `quiet`
        seconds). Absolute `timeout` — never hang a turn; reports ok=False."""
        first, last_growth, last_n = None, time.perf_counter(), -1
        t0 = time.perf_counter()
        while True:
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
        ok = bool(done.is_set() and (not n_expected or n >= n_expected))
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
                t_chunk = time.perf_counter()

                def w():
                    self.vis.render(p, emo="S2E", tag=tag)
                    done.set()
                th = threading.Thread(target=w, daemon=True)
                self._workers.append(th)
                th.start()
                fr, _, ok = self._collect(tag, done, n_expected=25)
                if not ok:
                    LOG.warning("collect-timeout tag=%s got=%d", tag, len(fr))
                th.join(timeout=65)
                n[0] += 1
                if fr:
                    if self._last_sil is None:
                        LOG.info("first listening frame (chunk %d)", n[0])
                    self._last_sil = fr[-1]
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
            self.state = "listening"
            return m
        done = threading.Event()

        def worker():
            self.vis.render(out, emo="S2E", tag="utt")
            done.set()
        th = threading.Thread(target=worker, daemon=True)
        self._workers.append(th)
        th.start()
        t = time.perf_counter()
        import soundfile as _sf
        try:
            n_exp = int(round(_sf.info(str(out)).duration * 25)) + 1
        except Exception:
            n_exp = 0
        frames, first_arrival, ok = self._collect("utt", done, n_expected=n_exp)
        m["render_ttff_s"] = round(first_arrival - t, 3)
        th.join(timeout=65)
        if not ok:
            m["collect_timeout"] = True
        if not frames:
            m["error"] = "no frames rendered"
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
            self.A.Player.stop()
        except Exception:
            pass
        for w in list(self._workers):
            w.join(timeout=max(0.1, timeout / max(1, len(self._workers))))
        if self._listen_thread is not None:
            self._listen_thread.join(timeout=5)
        return True

    def start_playback(self):
        if self._player is not None:
            try:
                self.A.Player.stop()
            except Exception:
                pass
        wavs = sorted(self.runs.glob("utt_*.wav"))
        player = self.A.Player(wavs[-1])
        self._player = player
        self._audio_t0 = player.start()
        self._audio_dur = player.duration()
        self._last_idx = -1
        self.state = "speaking"
        return self._audio_t0

    def current_frame(self):
        if self.state == "speaking" and self._audio_t0 is not None:
            el = time.perf_counter() - self._audio_t0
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
        return self._last_sil, self.state, 0.0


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
    from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit,
                                   QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget)
    import cv2
    app = QApplication(sys.argv)
    co = Coordinator()
    co.ensure_visual()
    co.state = "listening"
    stop = threading.Event()
    th = threading.Thread(target=co.listen_loop, args=(stop,), daemon=True)
    co._listen_thread = th
    th.start()
    refs = {}

    class MainWin(QMainWindow):
        def closeEvent(self, e):
            t = refs.get("timer")
            if t is not None:
                t.stop()
            co.shutdown(timeout=30.0)
            e.accept()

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
    mic = QPushButton("🎤 Mic 4s")
    side.addWidget(mic)
    state = QLabel("state: listening")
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
            co.turn_text(text)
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
            if not tick.shown:
                tick.shown = True
                LOG.info("first frame displayed, mode=%s", mode)
            h, w, _ = fr.shape
            pm = QPixmap.fromImage(QImage(fr.data, w, h, 3 * w,
                                          QImage.Format.Format_RGB888).copy())
            img.setPixmap(pm.scaled(img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation))
        state.setText("state: %s" % mode)
        offs = co.av_offsets[-50:]
        tele.setText("cpu %.1f%% • ram %dMB • vram %dMB • A/V %.3fs • drop %d • turn %s" % (
            cpu_pct(), rss_mb(), co._vram or vram_mb(),
            (statistics.mean(offs) if offs else 0.0),
            co.dropped + (co.vis.dropped if co.vis else 0),
            (co.turn_latencies[-1] if co.turn_latencies else "—")))

    timer.timeout.connect(tick)
    tick.n = 0
    tick.shown = False
    timer.start()
    refs["timer"] = timer
    LOG.info("ui shown, event loop starting")

    def keys(e):
        if e.key() == Qt.Key.Key_P:
            sidew.hide()
            win.showFullScreen()
        elif e.key() == Qt.Key.Key_Escape and not sidew.isVisible():
            win.showNormal()
            sidew.show()

    class MainWin(QMainWindow):
        def closeEvent(self, e):
            t = refs.get("timer")
            if t is not None:
                t.stop()
            co.shutdown(timeout=30.0)
            e.accept()

    # rehost into close-aware window
    main2 = MainWin()
    main2.setWindowTitle("Her — live (P=clean)")
    main2.setCentralWidget(c)
    main2.keyPressEvent = keys
    main2.resize(1100, 640)
    main2.show()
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
