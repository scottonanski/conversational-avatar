#!/usr/bin/env python3
"""11_sidebyside.py — the verdict test. No new tech, no tuning.

LEFT (544):  listening_30s_new frames 361-721, bit-verbatim, zero synthesis.
RIGHT (544): interactive Engine, same 15 s, scripted requests (smile ~4 s,
blink ~13 s), bridges exactly as the app plays them (banked morph / crossfade).
Stacked 1088x544 @24fps. Watch which one breathes.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import types
for name in ['PySide6', 'PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets']:
    sys.modules[name] = types.ModuleType(name)
m = sys.modules['PySide6.QtCore']
m.Qt = types.SimpleNamespace(Key=types.SimpleNamespace(Key_P=1, Key_Escape=2))
m.QTimer = object
m = sys.modules['PySide6.QtGui']
m.QImage = object
m.QPixmap = object
m = sys.modules['PySide6.QtWidgets']
for _c in ['QApplication', 'QGridLayout', 'QHBoxLayout', 'QLabel', 'QMainWindow',
           'QPushButton', 'QVBoxLayout', 'QWidget']:
    setattr(m, _c, object)
import importlib.util
spec = importlib.util.spec_from_file_location('ix', Path(__file__).resolve().parents[1] / "app" / "interactive.py")
ix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ix)

ROOT = Path(__file__).resolve().parents[1]
F544 = ROOT / "library" / "frames544"


def to544_pix(path):
    p544 = str(path).replace("library/frames", "library/frames544")
    im = cv2.imread(p544 if "library/bridges" not in str(path) else str(path))
    if im is None:
        im = cv2.imread(path)
    if im.shape[0] != 544 or im.shape[1] != 544:
        im = cv2.resize(im, (544, 544), interpolation=cv2.INTER_AREA)
    return im


def main():
    eng = ix.Engine()
    N = 361  # 361..721 = 15.04 s continuous (post-cut half)
    left = [cv2.imread(str(F544 / f"listening_30s_new_f{i:06d}.jpg")) for i in range(N, N + 361)]
    assert all(im is not None for im in left), "frames544 missing — run tools/09 first"
    right, kinds = [], []
    t0 = time.time()
    for f in range(361):
        if f == 96:
            eng.request("smile")
        if f == 300:
            eng.request("blink")
        kind, payload, info = eng.step()
        if kind == "pix":
            im = to544_pix(payload)
        else:
            im = cv2.resize(payload, (544, 544), interpolation=cv2.INTER_AREA)
        right.append(im)
        kinds.append(info)
    print(f"engine run: 361 steps in {time.time()-t0:.1f}s", flush=True)
    out = ROOT / "measurements" / "sidebyside_15s.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 24, (1088, 544))
    for l, r in zip(left, right):
        fr = np.hstack([l, r])
        cv2.putText(fr, "SOURCE (untouched)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (200, 200, 200), 2, cv2.LINE_AA)
        cv2.putText(fr, "APP (interactive)", (556, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (200, 200, 200), 2, cv2.LINE_AA)
        vw.write(fr)
    vw.release()
    import subprocess
    h264 = out.with_name("sidebyside_15s_h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", str(h264)], check=True)
    print("wrote", h264, f"{h264.stat().st_size/1e6:.1f} MB")
    from collections import Counter
    print(Counter(k.split()[0].split(':')[0] for k in kinds))


if __name__ == "__main__":
    raise SystemExit(main())
