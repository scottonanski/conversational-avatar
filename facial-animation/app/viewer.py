#!/usr/bin/env python3
"""viewer.py — lightweight PySide6 review app (Levels 1 + 2a baseline).

Lab mode: browse frames/clips, landmark overlay toggle, direct vs crossfade compare,
transition-duration slider, randomized idle/listening loop, fps + frame-time readout.
Clean mode (P): only the woman, square 1:1, no panels or text over her face. ESC exits.

Playback is photographic (QPixmap from derived LOSSY JPGs). No generative model.
RAM-bounded: LRU pixmap cache (max 48 frames). Originals in assets/ never touched.
"""
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel,
                               QListWidget, QMainWindow, QPushButton, QSlider, QSplitter,
                               QVBoxLayout, QWidget)

from renderer import crossfade, load_bgr

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "library" / "frames"
LMDIR = ROOT / "library" / "landmarks"
FPS = 24
CACHE_MAX = 48


class Cache(OrderedDict):
    def get_pix(self, path: Path) -> QPixmap:
        key = str(path)
        if key in self:
            self.move_to_end(key)
            return self[key]
        img = cv2.imread(key, cv2.IMREAD_COLOR)
        if img is None:
            img = 255 * __import__("numpy").ones((960, 960, 3), "uint8")
        h, w, _ = img.shape
        q = QImage(img.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        pm = QPixmap.fromImage(q)
        self[key] = pm
        while len(self) > CACHE_MAX:
            self.popitem(last=False)
        return pm


def load_clip_defs():
    d = json.load(open(ROOT / "library" / "clips.json"))
    return d["clips"]


class Viewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Facial Animation — Level 1/2a Review (P=clean preview)")
        self.cache = Cache()
        self.clips = load_clip_defs()
        self.idle = [c for c in self.clips if c["kind"] == "listening"]
        self.mode = "idle"  # idle | clip
        self.method = "crossfade"
        self.xfade_n = 6
        self.overlay = False
        self.playing = True
        self.queue: list[dict] = []
        self.cur_frames: list[Path] = []
        self.fi = 0
        self.blend_left = 0
        self.blend_from = None
        self.times: list[float] = []
        self.t_last = time.perf_counter()

        # --- UI ---
        self.img = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.img.setMinimumSize(480, 480)
        self.img.setStyleSheet("background:black;")
        side = QVBoxLayout()
        self.side_widget = QWidget()
        self.side_widget.setLayout(side)
        self.side_widget.setMaximumWidth(340)

        side.addWidget(QLabel("Clip library (green=idle/listening, amber=speaking-ref, blue=smile-offer)"))
        self.cliplist = QListWidget()
        for c in self.clips:
            mark = {"listening": "🟢", "speaking": "🟡", "expression": "🔵", "micro": "⚪"}.get(c["kind"], "⬜")
            self.cliplist.addItem(f"{mark} {c['id']} {c['_tag']} {c['source']}[{c['entry']}-{c['exit']}] {c['dur_s']}s")
        self.cliplist.itemClicked.connect(self.pick_clip)
        side.addWidget(self.cliplist, stretch=3)

        row = QHBoxLayout()
        self.methodbox = QComboBox()
        self.methodbox.addItems(["crossfade", "direct"])
        self.methodbox.currentTextChanged.connect(lambda t: setattr(self, "method", t))
        row.addWidget(QLabel("Transition:"))
        row.addWidget(self.methodbox)
        side.addLayout(row)

        self.durslider = QSlider(Qt.Orientation.Horizontal)
        self.durslider.setRange(0, 24)
        self.durslider.setValue(6)
        self.durslider.valueChanged.connect(self.durchanged)
        self.durlabel = QLabel("Blend 6f (0.25s)")
        side.addWidget(self.durlabel)
        side.addWidget(self.durslider)
        side.addWidget(QLabel("Levels 2b/3 (mesh warp, flow, RIFE): deferred — not in this build."))

        self.ovbox = QCheckBox("Landmark overlay (dots = debug, never in clean mode)")
        self.ovbox.toggled.connect(lambda v: setattr(self, "overlay", v))
        side.addWidget(self.ovbox)

        brow = QHBoxLayout()
        self.playbtn = QPushButton("⏸ Pause")
        self.playbtn.clicked.connect(self.toggle)
        self.idlebtn = QPushButton("▶ Randomized idle")
        self.idlebtn.clicked.connect(self.start_idle)
        brow.addWidget(self.playbtn)
        brow.addWidget(self.idlebtn)
        side.addLayout(brow)

        self.stat = QLabel("—")
        self.stat.setWordWrap(True)
        side.addWidget(self.stat)

        self.clean_hint = QLabel("P = clean 1:1 preview (no panels) • ESC exits • Space pauses")
        side.addWidget(self.clean_hint)

        split = QSplitter()
        split.addWidget(self.img)
        split.addWidget(self.side_widget)
        split.setStretchFactor(0, 3)
        self.setCentralWidget(split)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / FPS))
        self.start_idle()
        self.show()

    # --- control ---
    def durchanged(self, v):
        self.xfade_n = v
        self.durlabel.setText(f"Blend {v}f ({v/24:.2f}s)")

    def toggle(self):
        self.playing = not self.playing
        self.playbtn.setText("▶ Play" if not self.playing else "⏸ Pause")

    def pick_clip(self, item):
        cid = item.text().split()[1]
        c = next(x for x in self.clips if x["id"] == cid)
        self.mode = "clip"
        self.queue = [c]
        self.begin_clip(c)

    def start_idle(self):
        self.mode = "idle"
        # Prefer compatibility graph order when present (Checkpoint 2+); else shuffle pool.
        gpath = ROOT / "library" / "graph.json"
        if gpath.exists():
            try:
                g = json.load(open(gpath))
                gc = g["clips"]
                order = []
                for i, c in enumerate(gc):
                    t = g["transitions"][i] if i < len(g["transitions"]) else None
                    entry = c["entry"]
                    exit_ = t["use_exit"] if t else c["exit"]
                    if exit_ > entry:
                        order.append({"source": c["source"], "entry": entry, "exit": exit_,
                                      "id": f"g{i:02d}", "_tag": "graph", "kind": "listening",
                                      "dur_s": round((exit_ - entry) / 24, 2)})
                if sum(c["exit"] - c["entry"] for c in order) >= 200:
                    self.queue = order
                    self.begin_clip(self.queue.pop(0))
                    return
            except Exception:
                pass
        pool = [c for c in self.idle]
        random.shuffle(pool)
        self.queue = pool
        self.begin_clip(self.queue.pop(0))

    def clip_paths(self, c):
        return [FRAMES / f"{c['source']}_f{i:06d}.jpg" for i in range(c["entry"], c["exit"] + 1)]

    def begin_clip(self, c):
        if self.method == "crossfade" and self.cur_frames and self.blend_from is not None:
            pass
        self.cur_frames = self.clip_paths(c)
        # start crossfade from previous tail if we have one
        if self.method == "crossfade" and self.xfade_n > 0 and self.blend_from is not None:
            self.blend_left = min(self.xfade_n, len(self.cur_frames))
        else:
            self.blend_left = 0
        self.fi = 0

    # --- loop ---
    def tick(self):
        if not self.playing:
            return
        now = time.perf_counter()
        dt = (now - self.t_last) * 1000
        self.t_last = now
        self.times.append(dt)
        if len(self.times) > 120:
            self.times.pop(0)
        if self.fi >= len(self.cur_frames):
            # advance queue
            if self.mode == "idle":
                if not self.queue:
                    pool = [c for c in self.idle]
                    random.shuffle(pool)
                    self.queue = pool
                nxt = self.queue.pop(0)
            else:
                nxt = self.queue[0] if self.queue else None
                if nxt is None:
                    return
            # keep tail frame for blending
            tail = self.cur_frames[-1] if self.cur_frames else None
            self.cur_frames = self.clip_paths(nxt)
            self.fi = 0
            if self.method == "crossfade" and tail is not None and self.xfade_n > 0:
                self.blend_from = tail
                self.blend_left = min(self.xfade_n, len(self.cur_frames))
            else:
                self.blend_left = 0
                self.blend_from = None
            self.current_clip = nxt
        path = self.cur_frames[self.fi]
        if self.blend_left > 0 and self.blend_from is not None:
            t = 1.0 - self.blend_left / max(1, self.xfade_n)
            a = load_bgr(str(self.blend_from))
            b = load_bgr(str(path))
            if a.shape != b.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]))
            frame = crossfade(a, b, t)
            ok, buf = cv2.imencode(".jpg", frame)
            pm = QPixmap()
            pm.loadFromData(buf.tobytes())
            self.blend_left -= 1
            if self.blend_left == 0:
                self.blend_from = None
        else:
            if self.overlay:
                pm = self.overlay_pix(path)
            else:
                pm = self.cache.get_pix(path)
            self.blend_from = path
        self.img.setPixmap(pm.scaled(self.img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation))
        self.fi += 1
        if len(self.times) >= 30:
            import statistics
            p95 = sorted(self.times)[int(len(self.times) * 0.95)]
            self.stat.setText(f"{len(self.times)} ticks • mean {statistics.mean(self.times):.1f}ms "
                              f"p95 {p95:.1f}ms • target 41.7ms • cache {len(self.cache)}/{CACHE_MAX}\n"
                              f"mode={self.mode} method={self.method} blend={self.xfade_n}f")

    def overlay_pix(self, path: Path):
        import numpy as np
        stem = path.stem
        key = stem.replace("conversation_30s_", "").replace("gemini_generated_", "").replace("vaxNU_", "")
        # find npz: name matches derived stem
        npz = LMDIR / f"{stem}.npz"
        img = cv2.imread(str(path))
        if npz.exists():
            d = np.load(npz)
            lm = d["xyz"]
            h, w = img.shape[:2]
            for (x, y) in (lm[:, :2] * [w, h]).astype(int)[::3]:
                cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
        ok, buf = cv2.imencode(".jpg", img)
        pm = QPixmap()
        pm.loadFromData(buf.tobytes())
        return pm

    # --- clean preview ---
    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_P:
            self.side_widget.hide()
            self.showFullScreen()
        elif e.key() == Qt.Key.Key_Escape and not self.side_widget.isVisible():
            self.showNormal()
            self.side_widget.show()
        elif e.key() == Qt.Key.Key_Space:
            self.toggle()
        super().keyPressEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    Viewer()
    sys.exit(app.exec())
