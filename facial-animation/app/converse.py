#!/usr/bin/env python3
"""converse.py — standalone audiovisual conversational application.

Three independent systems, one thin coordinator:
  Chat   dialogue/chat.py    interchangeable LLM, session history.
  Visual dialogue/visual.py  photographic listening walk (FlashHead slot).
  Audio  dialogue/audio.py   mic in, STT out, TTS back (Whisper/Kokoro slots).

UI: photorealistic character left; conversation history + text input +
mic controls right. No memory systems, no cognitive layers.

Run:
  venv/bin/python app/converse.py            # full window
  venv/bin/python app/converse.py --selftest # headless wiring check, exit 0/1
"""
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dialogue.audio import stt_backend, tts_backend
from dialogue.chat import ChatSession


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail) if detail else ""))
        if not cond:
            ok = False

    # 1. Chat: session history works offline.
    chat = ChatSession(backend="echo")
    r = chat.respond("hello there")
    check("chat-reply", "hello there" in r, r[:80])
    check("chat-history", len(chat.history) == 3, "len=%d" % len(chat.history))

    # 2. Visual: listening engine steps without GPU models.
    try:
        from dialogue.visual import TalkingVisual, FLASHHEAD_AVAILABLE, FLASHHEAD_REASON
        vis = TalkingVisual()
        infos = []
        for _ in range(5):
            _, _, info = vis.step()
            infos.append(info)
        check("visual-step", len(infos) == 5, infos[-1][:90])
        vis.set_speaking(True)
        _, _, sp = vis.step()
        check("visual-speaking-flag", "speaking-placeholder" in sp, sp[:90])
        check("flashhead-honest", FLASHHEAD_AVAILABLE is False, FLASHHEAD_REASON[:80])
    except Exception as e:
        check("visual-step", False, "exception: %s" % e)

    # 3. Audio: slots report availability, never crash.
    try:
        sb, tb = stt_backend(), tts_backend()
        check("audio-stt-report", isinstance(sb, str), sb[:80])
        check("audio-tts-report", isinstance(tb, str), tb[:80])
        import sounddevice as sd
        devs = sd.query_devices()
        check("audio-mics", len(devs) > 0, "%d devices" % len(devs))
    except Exception as e:
        check("audio-slots", False, "exception: %s" % e)

    print("SELFTEST " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit,
                                   QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget)
    import cv2
    from dialogue.visual import TalkingVisual, FLASHHEAD_REASON

    app = QApplication(sys.argv)
    chat = ChatSession()
    vis = TalkingVisual()

    win = QMainWindow()
    win.setWindowTitle("Conversational Avatar — listening + talking (P=clean)")
    img = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
    img.setMinimumSize(480, 480)
    img.setStyleSheet("background:black;")

    side = QVBoxLayout()
    sidew = QWidget()
    sidew.setLayout(side)
    sidew.setMaximumWidth(380)

    hist = QTextEdit(readOnly=True)
    hist.setPlaceholderText("Conversation history…")
    side.addWidget(hist, stretch=3)

    row = QHBoxLayout()
    entry = QLineEdit()
    entry.setPlaceholderText("Type to her… (Enter sends)")
    send = QPushButton("Send")
    row.addWidget(entry, stretch=3)
    row.addWidget(send)
    side.addLayout(row)

    microw = QHBoxLayout()
    mic = QPushButton("🎤 Hold: type secs, click to record")
    mic_secs = QLineEdit("4")
    mic_secs.setMaximumWidth(50)
    microw.addWidget(mic)
    microw.addWidget(mic_secs)
    side.addLayout(microw)

    state = QLabel("state: listening")
    perf = QLabel("Chat backend: %s • STT: %s • TTS: %s" % (
        chat.backend, stt_backend(), tts_backend()))
    perf.setWordWrap(True)
    flash = QLabel("Speaking visual: photographic standby. FlashHead " + FLASHHEAD_REASON + ".")
    flash.setWordWrap(True)
    side.addWidget(state)
    side.addWidget(perf)
    side.addWidget(flash)
    side.addWidget(QLabel("P = clean 1:1 (her only) • ESC exits • Space pauses"))

    lay = QHBoxLayout()
    lay.addWidget(img, stretch=3)
    lay.addWidget(sidew)
    c = QWidget()
    c.setLayout(lay)
    win.setCentralWidget(c)

    cache = {}
    playing = {"t": 0.0}
    paused = {"v": False}

    def log(who, text):
        hist.append("<b>%s:</b> %s" % (who, text))

    def say(text):
        reply = chat.respond(text)
        log("You", text)
        log("Her", reply)
        # TTS: generate + play in background of the tick loop is overkill;
        # do it inline — visual flags speaking for an estimated duration.
        from dialogue import audio as A
        import tempfile
        wav = Path(tempfile.gettempdir()) / ("her_%d.wav" % int(time.time()))
        out, via = A.synthesize(reply, wav)
        log("sys", "voice via %s" % via)
        if out:
            vis.set_speaking(True)
            playing["t"] = time.time() + max(2.0, len(reply) / 14.0)
            A.play_wav(out)
        else:
            vis.set_speaking(True)
            playing["t"] = time.time() + max(2.0, len(reply) / 14.0)

    send.clicked.connect(lambda: (say(entry.text()), entry.clear()) if entry.text().strip() else None)
    entry.returnPressed.connect(lambda: (say(entry.text()), entry.clear()) if entry.text().strip() else None)

    def on_mic():
        try:
            secs = max(1.0, min(15.0, float(mic_secs.text())))
        except ValueError:
            secs = 4.0
        mic.setEnabled(False)
        state.setText("state: recording %.0fs — speak now" % secs)
        app.processEvents()
        import tempfile
        from dialogue import audio as A
        wav = Path(tempfile.gettempdir()) / "mic_in.wav"
        try:
            A.record_seconds(wav, secs)
            text, via = A.transcribe(wav)
            if text:
                say(text)
            else:
                log("sys", "didn't catch that (%s)" % via)
        except Exception as e:
            log("sys", "mic error: %s" % e)
        mic.setEnabled(True)

    mic.clicked.connect(on_mic)

    timer = QTimer(win)
    timer.setInterval(int(1000 / 24))

    def tick():
        if paused["v"]:
            return
        if vis.speaking and time.time() > playing["t"]:
            vis.set_speaking(False)
        kind, payload, info = vis.step()
        if kind == "pix":
            pm = cache.get(payload)
            if pm is None:
                frame = cv2.imread(payload)
                h, w, _ = frame.shape
                pm = QPixmap.fromImage(QImage(frame.data, w, h, 3 * w,
                                              QImage.Format.Format_BGR888).copy())
                cache[payload] = pm
                if len(cache) > 64:
                    cache.pop(next(iter(cache)))
        else:
            h, w, _ = payload.shape
            pm = QPixmap.fromImage(QImage(payload.data, w, h, 3 * w,
                                          QImage.Format.Format_BGR888).copy())
        img.setPixmap(pm.scaled(img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation))
        state.setText("state: %s • %s" % (
            "speaking" if vis.speaking else chat.backend + "/listening", info[:60]))

    timer.timeout.connect(tick)
    timer.start()

    def keys(e):
        if e.key() == Qt.Key.Key_P:
            sidew.hide()
            win.showFullScreen()
        elif e.key() == Qt.Key.Key_Escape and not sidew.isVisible():
            win.showNormal()
            sidew.show()
        elif e.key() == Qt.Key.Key_Space:
            paused["v"] = not paused["v"]

    win.keyPressEvent = keys
    win.resize(1100, 640)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else main())
