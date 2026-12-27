"""Drive the actual offscreen Qt presenter at wall-clock speed without devices.

Public API calls for synthesized replies, painting and cancellation stay live.
A 24 kHz output clock feeds AudioSystem._fill without opening an audio device.
No camera, microphone, PMM state, network provider or settings writes are used.
"""
import argparse
import json
import os
from pathlib import Path
import threading
import time
from unittest.mock import patch

import numpy as np

from app import main as app
from app.audio import audio
from app.config import settings
from scripts.render_motion_review import CASES


class SilentOutput:
    def __init__(self, system):
        self.system = system
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self.run, name="offscreen-audio")
        self.worker.start()

    @property
    def active(self):
        return not self.stopped.is_set()

    @property
    def time(self):
        return time.monotonic()

    def run(self):
        due = self.time
        pcm = np.zeros(self.system.out_sr//100, np.float32)
        while not self.stopped.wait(max(0., due-self.time)):
            self.system._fill(pcm, dac_time=due+.03)
            due += len(pcm)/self.system.out_sr

    def stop(self):
        self.stopped.set()
        self.worker.join()

    def close(self):
        self.stop()


def check(folder, incoming=None):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["KATE_LAUNCH_BACKEND"] = "echo"
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QLineEdit, QMainWindow

    settings().setdefault("vision", {})["enabled"] = False
    folder.mkdir(parents=True, exist_ok=True)
    co = app.Coordinator(folder, hands_free=False)
    model = co._recorded_motion
    assert model is not None and len(model.enabled) == len(model.meta["clips"])
    model.trace = []
    real_start, real_paint = co.start, co.mark_painted
    real_playback = co.start_playback
    joins = []
    trials = [("neutral", "Tell me more."), ("humour", "Tell me a joke."),
              ("interruption", "Where should we meet?"), ("concern", "It was a hard day.")]
    reports, failures, transitions = [], [], []
    painted = {}
    first = time.perf_counter()
    ready_time = None
    current = None
    timer = None
    idle_until = 0.
    interrupted = False
    reactions = {}
    guest_start = None
    guest_cursor = 0
    if incoming:
        from scipy.signal import resample_poly
        import soundfile as sf
        from app.vision.gnm_watcher import GNMWatcher
        samples, rate = sf.read(incoming, dtype="float32")
        assert rate == 24000
        guest = np.r_[np.zeros(16000, dtype=np.float32), resample_poly(samples, 2, 3),
                      np.zeros(16000, dtype=np.float32)]
        camera = GNMWatcher({"enabled": False})

    def silent_audio():
        co.audio = audio.get_shared()
        co.audio._out_stream = SilentOutput(co.audio)
        co.audio_status = "Offscreen playback clock"

    def playback(**kwargs):
        turn = co._turn
        previous = co._painted
        ready = co.state == "ready"
        real_playback(**kwargs)
        if ready and co.state == "speaking":
            assert previous is not None and turn.handoff_candidate is not None
            delta = (previous[1].at(previous[2])["seam"] - turn.handoff_carry["seam"]).norm().item()
            joins.append(dict(exact=previous[0] is turn.idle_bridge_frame, pose_l2=delta,
                              late_slots=co._session_slot()-turn.handoff_slot))

    def observe(candidate):
        real_paint(candidate)
        if candidate is None:
            return
        now = time.perf_counter()
        if co.state == "speaking" and co._turn is not None:
            turn = co._turn
            j = co._last_idx
            if 0 <= j < len(turn.frames) and turn.frames[j] is candidate[0]:
                painted.setdefault(j, now)
        elif co.state == "listening":
            bank = co._idle_bank
            name = bank.active_clip_name()
            if name and (not transitions or transitions[-1] != name):
                transitions.append(name)
            if bank.last_response and name in bank.clips:
                start, event = bank.last_response
                index = candidate[2]
                slot = bank._active_slot + index
                base = bank.clips[name]
                if (start <= slot < start+event.length and index < len(base.frames)
                        and candidate[0] is not base.frames[index]):
                    a = candidate[0][110:380, 123:390]
                    b = base.frames[index][110:380, 123:390]
                    diff = float(np.abs(a.astype(float)-b).mean())
                    r = reactions.setdefault(event.source, dict(kind=event.kind, first_visible_ms=None,
                                                                 peak_mae=0., while_hearing=False))
                    r["peak_mae"] = max(r["peak_mae"], round(diff, 2))
                    if diff > 2.:
                        if r["first_visible_ms"] is None:
                            r["first_visible_ms"] = (slot-event.slot)*40
                        r["while_hearing"] |= co.voice_provisional

    def step():
        nonlocal current, idle_until, ready_time, interrupted
        nonlocal guest_start, guest_cursor
        now = time.perf_counter()
        if co.state == "error" or now-first > 130:
            raise RuntimeError((co.state, list(co.transcript)))
        window = next(w for w in QApplication.topLevelWidgets() if isinstance(w, QMainWindow))
        if current is None:
            if (now < idle_until or co.state != "listening" or co._painted is None
                    or len(co._idle_bank.clips) != len(model.segments)):
                return
            if ready_time is None:
                ready_time = now-first
            if incoming and not reports:
                if guest_start is None:
                    co.vision = camera
                    guest_start = now
                    co.hands_free = True
                end = min(len(guest), int((now-guest_start)*16000))
                if end > guest_cursor:
                    co.audio._capture(guest[guest_cursor:end])
                    guest_cursor = end
                if now-guest_start > len(guest)/16000+4:
                    raise RuntimeError("The synthetic guest did not start a real voice turn")
                return
            if len(reports) == len(trials):
                timer.stop()
                window.close()
                return
            _, text = trials[len(reports)]
            painted.clear()
            interrupted = False
            entry = window.findChild(QLineEdit)
            entry.setText(text)
            entry.returnPressed.emit()
            current = co._turn
            if current is None:
                raise RuntimeError("Typed turn did not start")
            return
        name = trials[len(reports)][0]
        if name == "interruption" and not interrupted and len(painted) >= 35:
            interrupted = True
            co.cancel_turn()
        if co._turn is not None or co.state != "listening":
            return
        if not painted:
            raise RuntimeError((name, list(co.transcript)))
        count = len(current.frames)
        expected = max(painted)+1 if interrupted else count
        gaps = 1000*np.diff(list(painted.values()))
        result = dict(scene=name, expected=expected, rendered=count, painted=len(painted),
                      missing=sorted(set(range(expected))-set(painted)), interrupted=interrupted,
                      first_paint_ms=round(1000*(min(painted.values())-current.start), 1),
                      interval_median_ms=round(float(np.median(gaps)), 1),
                      interval_p95_ms=round(float(np.percentile(gaps, 95)), 1),
                      max_interval_ms=round(float(gaps.max()), 1), parts=len(current.parts))
        print(result, flush=True)
        reports.append(result)
        current = None
        idle_until = now + (3.6 if incoming and name == "neutral" else
                            2.5 if name == "humour" else 1.35)

    def watch():
        nonlocal current
        try:
            if guest_start is not None and not reports and current is None and co._turn is not None:
                current = co._turn
                co.hands_free = False
            # Deliver synthetic watcher messages without opening a webcam.
            # Exercise camera-only listening between the first two turns.
            if incoming and len(reports) == 1 and current is None and time.perf_counter() >= idle_until-2.3:
                camera._handle_message(dict(status="ok", present=True, cue="smiling"))
            step()
        except Exception as exc:
            failures.append(exc)
            timer.stop()
            QApplication.closeAllWindows()

    def start():
        nonlocal timer
        real_start()
        timer = QTimer(QApplication.instance())
        timer.timeout.connect(watch)
        timer.start(10)

    def streaming(_):
        return len(reports) == 1

    def reply(_):
        return CASES[trials[len(reports)][0]][0]

    with patch.object(app, "Coordinator", return_value=co), \
            patch.object(co, "ensure_audio", silent_audio), \
            patch.object(co, "start_playback", playback), \
            patch.object(co, "start", start), patch.object(co, "mark_painted", observe), \
            patch.object(type(co.chat), "streaming", property(streaming)), \
            patch.object(co.chat, "generate", reply), \
            patch.object(co.chat, "sentences", lambda *_: iter(CASES["humour"])):
        try:
            app.main_ui()
        except SystemExit as exc:
            if exc.code:
                raise
    if failures:
        raise failures[0]
    report = dict(output="offscreen", ready_s=round(ready_time, 2), reactions=reactions, joins=joins,
                  takes=sorted(map(int, model.enabled)), messages=reports,
                  listening=transitions, dropped=co.dropped, underruns=co.audio.underruns)
    filename = "qt-listening.json" if incoming else "qt-playback.json"
    (folder/filename).write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)
    assert len(reports) == 4 and reports[1]["parts"] == 2 and reports[2]["interrupted"]
    assert len(joins) == 4 and all(j["exact"] and j["pose_l2"] == 0 for j in joins)
    assert "interrupt_return" in transitions and "speech_return" in transitions
    if incoming:
        assert reactions["prosody"]["while_hearing"]
        assert reactions["camera"]["peak_mae"] > 2.
    assert not co.dropped and not co.audio.underruns and not any(r["missing"] for r in reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--incoming", type=Path)
    args = parser.parse_args()
    check(args.folder, args.incoming)
