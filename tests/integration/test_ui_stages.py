#!/usr/bin/env python3
"""test_ui_stages.py — native UI presentation test, staged isolation.

Stage A (no model): original portrait -> QLabel pixmap. Proves QImage/
QPixmap conversion + presentation path shows non-black pixels.
Stage B (no model): known-good prerecorded frames (existing mp4) cycled
through the same present path. Proves sequential presentation works.
Stage C (model): live generated silence frame through the same path.
Proves generation+delivery reach presentation.

Run headless: QT_QPA_PLATFORM=offscreen. Exit 0 iff every stage presents.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = Path = __import__("pathlib").Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "third_party/fast-float"))

import numpy as np  # noqa: E402


def shown_pixels(widget):
    from PySide6.QtGui import QImage
    pix = widget.grab()
    img = pix.toImage().convertToFormat(QImage.Format.Format_RGB888)
    import numpy as _np
    h, w = img.height(), img.width()
    bits = img.constBits()
    try:
        n = int(bits)
        import ctypes
        arr = _np.frombuffer(
            ctypes.cast(n, ctypes.POINTER(ctypes.c_ubyte * (h * w * 3))).contents,
            dtype=_np.uint8)
    except (TypeError, ValueError):
        arr = _np.frombuffer(bytes(bits), dtype=_np.uint8)
    return arr.reshape(h, w, 3)


def present(widget, rgb):
    from PySide6.QtGui import QImage, QPixmap
    h, w, _ = rgb.shape
    pm = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
    widget.setPixmap(pm.scaled(widget.size(), __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.AspectRatioMode.KeepAspectRatio,
                               __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.SmoothTransformation))
    widget.repaint()
    __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication.processEvents()


def main():
    from PySide6.QtWidgets import QApplication, QLabel
    from PySide6.QtCore import Qt
    import cv2
    app = QApplication(sys.argv)
    img = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
    img.resize(480, 480)
    img.show()
    app.processEvents()

    # Stage A: original portrait
    from app.animation.visual import PORTRAIT

    por = cv2.imread(str(PORTRAIT))
    assert por is not None, "portrait missing"
    present(img, cv2.cvtColor(por, cv2.COLOR_BGR2RGB))
    a = shown_pixels(img)
    assert a.mean() > 5, "stage A: portrait presented black (mean=%.2f)" % a.mean()
    print("PASS stage A portrait presented, mean=%.1f" % a.mean())

    # Stage B: known-good prerecorded frames (existing FF output)
    cands = sorted((BASE / "runs_ff").glob("ff_speech_s2e.mp4"))
    assert cands, "no prerecorded mp4 found"
    cap = cv2.VideoCapture(str(cands[0]))
    n, means = 0, []
    while True:
        ok, fr = cap.read()
        if not ok or n >= 10:
            break
        present(img, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        m = shown_pixels(img).mean()
        means.append(round(float(m), 1))
        n += 1
    assert n > 0 and all(m > 5 for m in means), "stage B: prerecorded frames black %s" % means
    print("PASS stage B prerecorded frames presented, n=%d means=%s" % (n, means[:5]))

    # Stage C: live generated frame through the same path
    from app.main import Coordinator
    co = Coordinator()
    co.ensure_visual()
    import threading
    stop = threading.Event()
    t = threading.Thread(target=co.listen_loop, args=(stop,), daemon=True)
    co.state = "listening"
    t.start()
    import time
    t0 = time.perf_counter()
    got = None
    while time.perf_counter() - t0 < 60:
        got, _, _ = co.current_frame()
        if got is not None:
            break
        time.sleep(0.5)
    stop.set()
    t.join(10)
    assert not t.is_alive(), "stage C: listening worker failed to stop"
    assert got is not None, "stage C: no live frame generated in 60s"
    present(img, got)
    m = shown_pixels(img).mean()
    assert m > 5, "stage C: live frame presented black (mean=%.2f)" % m
    print("PASS stage C live frame presented, mean=%.1f" % m)
    co.shutdown(timeout=10.0)
    print("UI-STAGES ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
