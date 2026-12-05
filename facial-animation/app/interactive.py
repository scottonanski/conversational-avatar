#!/usr/bin/env python3
"""interactive.py — controllable photographic digital human (research app).

Engine, not sequencer: idle walk runs forever; behavior buttons take effect at the
next anchor boundary via banked morph bridges or instant crossfades (jump gate).
No restarts, no jumps, no pre-rendered video. Unsupported behaviors are disabled
with stated reasons — nothing is faked. Live perf: FPS, frame ms, RSS, VRAM.
"""
import csv
import json
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QPushButton, QVBoxLayout, QWidget)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from renderer import crossfade

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "library" / "frames"
BANK = ROOT / "library" / "bridges"
FPS, N, GATE = 24, 6, 9.0
BEHAVIORS = ["neutral", "listening", "smile", "blink", "thinking"]
ANCHOR_OF = {"neutral": ["neutral-1", "neutral-2"],
             "listening": ["neutral-1", "neutral-2", "think-1", "think-2"],
             "smile": ["smile-1", "smile-2"],
             "blink": ["blink-1", "blink-2"],
             "thinking": ["think-1", "think-2"]}
DISABLED = {"look-left": "no gaze range in assets (span 0.03)",
            "look-right": "no gaze range in assets (span 0.03)",
            "talking": "dialogue-only bursts; no neutral speech asset",
            "surprise": "no asset in any category yet"}


class PixCache(OrderedDict):
    def get(self, key: str):
        if key in self:
            self.move_to_end(key)
            return self[key]
        img = cv2.imread(key)
        h, w, _ = img.shape
        pm = QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy())
        self[key] = pm
        while len(self) > 64:
            self.popitem(last=False)
        return pm


def lm_px(src, i):
    """Landmark pixels at 960 analysis space (npz stores normalized 0-1)."""
    import numpy as np
    return (np.load(ROOT / "library" / "landmarks" / f"{src}_f{i:06d}.npz")["xyz"][:, :2]
            .astype(np.float64) * 960.0)


class Engine:
    def __init__(self):
        self.anchors = {a["name"]: a for a in json.load(open(BANK / "anchors.json"))["anchors"]}
        self.cache = PixCache()
        self.events = []
        # blink subwindows: ±12f around first blink run in each blink anchor
        rows = list(csv.DictReader(open(ROOT / "library" / "metrics.csv")))
        bl = {(m["source"], int(m["frame_index"])): float(m.get("blink") or 0) for m in rows}
        self.blinkwin = {}
        for an in ("blink-1", "blink-2"):
            a = self.anchors[an]
            hits = [i for i in range(a["entry"], a["exit"] + 1) if bl.get((a["source"], i), 0) > 0.5]
            b = hits[0] if hits else (a["entry"] + a["exit"]) // 2
            self.blinkwin[an] = (max(a["entry"], b - 12), min(a["exit"], b + 12))
        self.state = "listening"
        self.queued = None
        self.hold_until = 0
        self.cur = self.anchors["neutral-1"]
        self.fi = self.cur["entry"]
        self.bridge = []
        self.playing_win = (self.cur["source"], self.cur["entry"], self.cur["exit"])
        self.log("start", "listening walk")

    def log(self, kind, detail):
        self.events.append({"t": round(time.time(), 2), "kind": kind, "detail": detail})

    def frame_path(self, src, i):
        return str(FRAMES / f"{src}_f{i:06d}.jpg")

    def request(self, behavior):
        if behavior == self.state and self.queued is None:
            return
        if self.queued and self.queued != behavior:
            self.log("supersede", f"{self.queued} dropped for {behavior}")
        self.queued = behavior
        self.log("request", behavior)

    def step(self):
        """Advance one frame. Returns (QPixmap key or ndarray-kind, info)."""
        # responsive requests: compatible joins (<GATE from the CURRENT frame)
        # engage immediately with a live crossfade; harder joins wait for the
        # anchor boundary where a banked morph bridge exists. Never jumps.
        if self.queued and not self.bridge:
            src, e, x = self.playing_win
            if x - self.fi > N:
                import numpy as np
                la = lm_px(src, self.fi)
                best = None
                for an in ANCHOR_OF[self.queued]:
                    a = self.anchors[an]
                    lb = lm_px(a["source"], a["entry"])
                    j = float(np.sqrt(((la - lb) ** 2).sum(axis=1).mean()))
                    if best is None or j < best[0]:
                        best = (j, an, a)
                if best and best[0] < GATE:
                    j, an, a = best
                    apath = self.frame_path(src, self.fi)
                    bpath = self.frame_path(a["source"], a["entry"])
                    self.bridge = [((apath, bpath, (k + 1) / (N + 1)), "crossfade-fast")
                                   for k in range(N)]
                    self.playing_win = (a["source"], a["entry"], a["exit"])
                    self.fi = a["entry"]
                    self._cur = an
                    self.log("engage", f"->{self.queued} fast@{j:.1f}px")
                    self.state = self.queued
                    self.queued = None
                    self.hold_until = time.time() + (4 if self.state in ("smile", "thinking") else 0)
        if self.bridge:
            item, kind = self.bridge.pop(0)
            if isinstance(item, str):
                return ("pix", item, f"bridge:{kind}")
            # live crossfade between stored endpoints
            a, b, t = item
            ia = cv2.imread(a)
            ib = cv2.imread(b)
            fr = crossfade(ia, ib, t)
            return ("arr", fr, f"bridge:{kind}")
        src, e, x = self.playing_win
        if self.fi > x:
            self._arrive()
            return self.step()
        p = self.frame_path(src, self.fi)
        info = f"{self.state} {src}[{self.fi}]"
        self.fi += 1
        return ("pix", p, info)

    def _arrive(self):
        # finished a window (or bridge done before call): decide next
        target = self.queued or self._idle_next()
        if self.queued:
            self.log("engage", f"{self.state}->{target}")
            self.state = target
            self.queued = None
            self.hold_until = time.time() + (4 if target in ("smile", "thinking") else 0)
        elif self.state == "blink" or (self.state in ("smile", "thinking")
                                        and time.time() > self.hold_until and self.hold_until):
            self.log("auto-return", f"{self.state}->listening")
            self.state = "listening"
            target = "listening"
        else:
            target = self.state
        # choose anchor of target behavior with cheapest entry from current exit
        cands = []
        for an in ANCHOR_OF[target]:
            a = self.anchors[an]
            if target == "blink":
                e0, e1 = self.blinkwin[an]
            else:
                e0, e1 = a["entry"], a["exit"]
            # jump from current position exit
            cur_src, _, cur_x = self.playing_win
            import numpy as np
            la = lm_px(cur_src, min(cur_x, self.fi - 1))
            lb = lm_px(a["source"], e0)
            j = float(np.sqrt(((la - lb) ** 2).sum(axis=1).mean()))
            cands.append((j, an, e0, e1))
        cands.sort()
        # rotate: exclude just-played anchor so idle/listening wander (banked edges
        # exist for every pair, so rotation never forces a bad join)
        others = [c for c in cands if c[1] != self._cur_anchor()]
        if others:
            cands = others
        j, an, e0, e1 = cands[0]
        a = self.anchors[an]
        # bridge from previous window exit to anchor entry
        cur_src, _, cur_x = self.playing_win
        d = BANK / f"{self._cur_anchor()}_to_{an}"
        if (d / "f000.jpg").exists() and cur_x == self.anchors[self._cur_anchor()]["exit"]:
            self.bridge = [(str(d / f"f{k:03d}.jpg"), "morph-banked") for k in range(N)]
        else:
            # live crossfade from actual current frame (compatible or fallback)
            bpath = self.frame_path(a["source"], e0)
            apath = self.frame_path(cur_src, min(cur_x, self.fi - 1))
            self.bridge = [((apath, bpath, (k + 1) / (N + 1)), "crossfade-live") for k in range(N)]
        self.playing_win = (a["source"], e0, e1)
        self.fi = e0
        self._cur = an
        self.log("window", f"{an} {a['source']}[{e0}-{e1}] via-{self.bridge[0][1] if self.bridge else 'direct'}")

    def _cur_anchor(self):
        return getattr(self, "_cur", "neutral-1")

    def _idle_next(self):
        return self.state  # anchor choice inside _arrive rotates via jump minimization


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photographic Digital Human — Interactive Research (P=clean)")
        self.eng = Engine()
        self.img = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.img.setMinimumSize(480, 480)
        self.img.setStyleSheet("background:black;")
        side = QVBoxLayout()
        self.sidew = QWidget()
        self.sidew.setLayout(side)
        self.sidew.setMaximumWidth(320)
        self.statelbl = QLabel("state: listening")
        side.addWidget(self.statelbl)
        grid = QGridLayout()
        self.btns = {}
        order = ["neutral", "listening", "smile", "blink", "thinking",
                 "look-left", "look-right", "talking", "surprise"]
        for i, b in enumerate(order):
            btn = QPushButton(b.title())
            if b in DISABLED:
                btn.setEnabled(False)
                btn.setToolTip("Unsupported: " + DISABLED[b])
            else:
                btn.clicked.connect(lambda _, x=b: self.eng.request(x))
            grid.addWidget(btn, i // 3, i % 3)
            self.btns[b] = btn
        side.addLayout(grid)
        side.addWidget(QLabel("Look/Talking/Surprise disabled: assets cannot support them (see tooltip)."))
        self.perf = QLabel("—")
        self.perf.setWordWrap(True)
        side.addWidget(self.perf)
        lay = QHBoxLayout()
        lay.addWidget(self.img, stretch=3)
        lay.addWidget(self.sidew)
        c = QWidget()
        c.setLayout(lay)
        self.setCentralWidget(c)
        self.times = []
        self.t0 = time.perf_counter()
        self.nframes = 0
        self.vram = "?"
        self.rss0 = self._rss()
        self.vtimer = QTimer(self)
        self.vtimer.timeout.connect(self._poll_gpu)
        self.vtimer.start(1000)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / FPS))
        self._poll_gpu()
        self.show()

    def _rss(self):
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        return float(line.split()[1]) / 1024
        except Exception:
            return -1
        return -1

    def _poll_gpu(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            self.vram = out.split()[0] + " MB"
        except Exception:
            self.vram = "n/a"

    def tick(self):
        t = time.perf_counter()
        kind, payload, info = self.eng.step()
        if kind == "pix":
            pm = self.eng.cache.get(payload)
        else:
            import numpy as np
            h, w, _ = payload.shape
            pm = QPixmap.fromImage(QImage(payload.data, w, h, 3 * w,
                                           QImage.Format.Format_BGR888).copy())
        self.img.setPixmap(pm.scaled(self.img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation))
        dt = (time.perf_counter() - t) * 1000
        self.times.append(dt)
        if len(self.times) > 120:
            self.times.pop(0)
        self.nframes += 1
        import statistics
        p95 = sorted(self.times)[int(len(self.times) * 0.95)] if len(self.times) > 10 else 0
        self.statelbl.setText(f"state: {self.eng.state}"
                              + (f" → queued: {self.eng.queued}" if self.eng.queued else ""))
        self.perf.setText(f"fps {self.nframes/(time.perf_counter()-self.t0):.1f} target 24\n"
                          f"frame mean {statistics.mean(self.times):.1f}ms p95 {p95:.1f}ms / 41.7ms\n"
                          f"RAM {self._rss():.0f} MB (+{self._rss()-self.rss0:.0f})  VRAM {self.vram}\n"
                          f"{info}\ncache {len(self.eng.cache)}/64")

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_P:
            self.sidew.hide()
            self.showFullScreen()
        elif e.key() == Qt.Key.Key_Escape and not self.sidew.isVisible():
            self.showNormal()
            self.sidew.show()
        super().keyPressEvent(e)

    def closeEvent(self, e):
        sess = {"events": self.eng.events, "frames": self.nframes,
                "note": "interactive session log: runtime selection, banked bridges"}
        json.dump(sess, open(ROOT / "measurements" / "interactive_session.json", "w"), indent=2)
        super().closeEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    Main()
    sys.exit(app.exec())
