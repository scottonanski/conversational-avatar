"""Wall-clock interaction through Qt, voice capture, an in-memory PMM and the installed model."""

import argparse
import csv
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app import main as app
from app.audio import audio
from app.config import settings
from app.vision.gnm_watcher import GNMWatcher
from pmm.mind.cognition import MerkleMindRuntime
from pmm.mind.merkle_graph import MerkleMemeGraph
from scripts.check_motion_playback import SilentOutput

# In reply two the simulated guest starts talking over Kate. In reply four
# the second clause arrives late. Neither condition is signalled to the avatar.
REPLIES = [
    "Oh, that's wonderful! What did you make?",
    "I think I remember it. Was that the little wooden boat we used to play with down by the river?",
    "I'm sorry. Waiting like that can be exhausting.",
    "I remember that. We got soaked, and I still laugh about it.",
    "You're right. That wasn’t funny. I'm listening.",
    "Maybe Paul could bring five small blue boxes by the front door.",
]


class Dialogue:
    """Exercise both the streaming and background reflection paths without an LLM."""

    engine_id = "fixture"

    def __init__(self, delay):
        self.delay = delay
        self.index = -1
        self.reflections = 0
        self.done = threading.Event()

    def close(self):
        self.done.set()

    def warmup(self):
        pass

    def supports_vision(self):
        return False

    def stream_dialogue(self, prompt, messages, *, image_b64=None, cancel=None):
        self.index += 1
        i = self.index
        text = REPLIES[i]
        if cancel.wait(0.48 if i != 5 else 3.8):
            return
        if i == 3:
            yield "I remember that. "
            if cancel.wait(self.delay):
                return
            text = text[len("I remember that. ") :]
        for word in text.split():
            if cancel.wait(0.045):
                return
            yield word + " "

    def complete_json(self, *args, **kwargs):
        self.reflections += 1
        self.done.wait(7.5 if self.reflections == 1 else 0.22)
        return None


class RecordOutput(SilentOutput):
    def run(self):
        self.blocks = []
        due = self.time
        pcm = np.zeros(240, np.float32)
        while not self.stopped.wait(max(0.0, due - self.time)):
            self.system._fill(pcm, dac_time=due + 0.03)
            self.blocks.append((due + 0.03, pcm.copy()))
            due += 0.01


def run(root, folder, delay):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.pop("KATE_PMM_LEGACY", None)
    os.environ["KATE_LAUNCH_BACKEND"] = "pmm"
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QLineEdit, QMainWindow

    folder.mkdir(exist_ok=True, parents=True)
    settings()["vision"].update(enabled=False, send_image=False)
    co = app.Coordinator(folder, hands_free=True)
    assert co.chat.streaming and co._recorded_motion
    model = co._recorded_motion
    model.trace = []
    provider = Dialogue(delay)
    graph = MerkleMemeGraph(":memory:")
    co.chat._mind = MerkleMindRuntime(graph, provider, is_interaction_busy=co._is_live_interaction_busy)
    voice = {}
    for name in ["idea", "question", "worry", "story"]:
        data, sr = sf.read(root / f"{name}-guest.wav", dtype="float32")
        assert sr == 24000
        voice[name] = (data, resample_poly(data, 2, 3).astype(np.float32))
    camera = GNMWatcher({"enabled": False})
    first = time.monotonic()
    output = None

    def connect():
        nonlocal output
        co.audio = audio.get_shared()
        co.audio._out_stream = output = RecordOutput(co.audio)
        co.audio._in_stream = SimpleNamespace(active=True, stop=lambda: None, close=lambda: None)
        co.audio.echo_route = SimpleNamespace(close=lambda: None)
        co.audio_status = "Simulated duplex"
        co.vision = camera

    real_start, real_paint, real_play = co.start, co.mark_painted, co.start_playback
    queue = co._queue_speech_parts
    resume = []

    def enqueue(t):
        before = t.in_pause
        previous = co._painted
        queue(t)
        if before and not t.in_pause:
            resume.append(
                dict(
                    slot=co._session_slot(),
                    exact=previous[0] is t.idle_bridge_frame,
                    index=t.resume_frame,
                    frame=t.handoff_slot,
                    clip=t.handoff_clip,
                )
            )

    timeline = []
    heard = []
    responses = []
    joins = []
    reports = []
    errors = []
    states = []
    painted = {}
    start_t = None
    current = None
    timer = None
    prev = None
    last_response = None
    quiet_t = 0
    guest_t = 0
    guest_name = None
    next_mic = 0
    turn_t = 0
    thinking_time = None
    playing_t = None

    def log(*vals):
        print(round(time.monotonic() - (start_t or first), 3), *vals, flush=True)

    def play(**kw):
        nonlocal playing_t
        t = co._turn
        prev = co._painted
        was = co.state
        real_play(**kw)
        if was == "ready" and co.state == "speaking":
            playing_t = time.monotonic()
            same = prev[0] is t.idle_bridge_frame
            dt = co._session_slot() - t.handoff_slot if t.handoff_slot is not None else None
            joins.append((same, dt))
            log("start", len(reports), same, dt)

    def paint(candidate):
        nonlocal last_response
        real_paint(candidate)
        if candidate is None or start_t is None:
            return
        now = time.monotonic()
        bank = co._idle_bank
        frame, track, index = candidate
        j = -1
        if co.state == "speaking" and co._turn is not None:
            j = co._last_idx
            if 0 <= j < len(co._turn.frames) and co._turn.frames[j] is frame:
                painted.setdefault(j, now)
            else:
                j = -1
        if bank.last_response is not None and last_response is not bank.last_response:
            last_response = bank.last_response
            slot, e = last_response
            responses.append((slot, e.kind, e.source))
        if timeline and timeline[-1][1] is frame:
            return
        timeline.append(
            (
                now,
                frame,
                co.state,
                j,
                bank.active_clip_name(),
                index,
                co.chat.mind_activity(),
                co.voice_provisional,
                len(reports),
                co._session_slot(),
            )
        )

    def send_guest(key, now):
        nonlocal guest_t, guest_name
        guest_name = key
        guest_t = now
        heard.append((key, now))
        log("guest", key)

    def step():
        nonlocal start_t, current, quiet_t, turn_t, next_mic, guest_name, thinking_time, playing_t
        nonlocal prev
        now = time.monotonic()
        if now - first > 165 or co.state == "error":
            raise RuntimeError((co.state, list(co.transcript)))
        if start_t is None:
            if co.state != "listening" or len(co._idle_bank.clips) != len(model.segments):
                return
            start_t = quiet_t = now
            next_mic = 0
            log("ready", round(now - first, 3))
        window = next(w for w in QApplication.topLevelWidgets() if isinstance(w, QMainWindow))
        end = int((now - start_t) * 16000)
        if end > next_mic:
            x = np.zeros(end - next_mic, np.float32)
            if guest_name:
                wav = voice[guest_name][1]
                offset = round((guest_t - start_t) * 16000)
                a = max(offset, next_mic)
                b = min(end, offset + len(wav))
                if b > a:
                    x[a - next_mic : b - next_mic] = wav[a - offset : b - offset]
                if guest_name in ("question", "worry") and 0.65 < now - guest_t < 2.45:
                    camera._handle_message(
                        dict(
                            status="ok",
                            present=True,
                            cue="concerned" if guest_name == "worry" else "surprised",
                        )
                    )
                if end > offset + len(wav):
                    guest_name = None
            co.audio._capture(x)
            next_mic = end
        phase = (co.state, co._idle_bank.active_clip_name(), co.voice_provisional, co.chat.mind_activity())
        if phase != prev:
            states.append((round(now - start_t, 3), *phase))
            prev = phase
        n = len(reports)
        if co._turn is not None and current is None:
            current = co._turn
            turn_t = now
            painted.clear()
            playing_t = None
            log("turn", n)
        if current is not None:
            if n == 1 and playing_t is not None and now - playing_t > 1.15 and len(heard) == 2:
                send_guest("worry", now)
            if co._turn is not None:
                return
            if not painted:
                raise RuntimeError((n, list(co.transcript)))
            stop = current.cancel.is_set()
            expected = max(painted) + 1 if stop else len(current.frames)
            missing = sorted(set(range(expected)) - set(painted))
            dur = np.diff(list(painted.values()))
            reports.append(
                dict(
                    turn=n,
                    heard=current.text,
                    reply=current.reply,
                    expected=expected,
                    painted=len(painted),
                    missing=missing,
                    interrupted=stop,
                    parts=len(current.parts),
                    first_s=round(min(painted.values()) - turn_t, 3),
                    last_s=round(now - start_t, 3),
                    longest_interval=round(float(max(dur)), 3),
                    p95_interval=round(float(np.percentile(dur, 95)), 3),
                )
            )
            log(reports[-1])
            quiet_t = now
            current = None
            return
        if n == 0 and not heard and now - quiet_t > 0.95:
            send_guest("idea", now)
        elif n == 1 and len(heard) == 1:
            if co._idle_bank.active_is_thinking() and thinking_time is None:
                thinking_time = now
            if (thinking_time is not None and now - thinking_time > 0.24) or now - quiet_t > 8.7:
                send_guest("question", now)
        elif n == 3 and len(heard) == 3 and now - quiet_t > 2.0:
            send_guest("story", now)
        elif n in [4, 5] and now - quiet_t > 2.7:
            text = ["That wasn't funny.", "Could you tell me what to bring?"][n - 4]
            field = window.findChild(QLineEdit)
            field.setText(text)
            field.returnPressed.emit()
        elif n == 6 and now - quiet_t > 3.1:
            timer.stop()
            window.close()

    def watch():
        try:
            step()
        except Exception as e:
            errors.append(e)
            timer.stop()
            QApplication.closeAllWindows()

    def start():
        nonlocal timer
        real_start()
        timer = QTimer(QApplication.instance())
        timer.timeout.connect(watch)
        timer.start(8)

    with (
        patch.object(app, "Coordinator", return_value=co),
        patch.object(co, "_queue_speech_parts", enqueue),
        patch.object(co, "ensure_audio", connect),
        patch.object(co, "mark_painted", paint),
        patch.object(co, "start_playback", play),
        patch.object(co, "start", start),
    ):
        try:
            app.main_ui()
        except SystemExit as e:
            if e.code:
                raise
    graph.close()
    if errors:
        raise errors[0]
    end = timeline[-1][0]
    count = int((end - start_t) * 25) + 1
    voiceout = np.zeros(count * 960, np.float32)
    for t, data in [*output.blocks, *[(t, voice[key][0]) for key, t in heard]]:
        a = round((t - start_t) * 24000)
        b = min(a + len(data), len(voiceout))
        if b > max(a, 0):
            voiceout[max(0, a) : b] += data[max(0, -a) : b - a]
    sf.write(folder / "continuous.wav", voiceout / max(1.0, 1.01 * abs(voiceout).max()), 24000)
    times = np.array([row[0] - start_t for row in timeline])
    grid = np.arange(count) / 25
    # Reconstruct the wall-clock display from the nearest Qt paint for
    # each 40 ms review slot. The unresampled paint log is authoritative.
    idx = np.maximum(0, np.searchsorted(times, grid, side="right") - 1)
    later = np.minimum(len(times) - 1, idx + 1)
    idx = np.where(abs(times[later] - grid) < abs(times[idx] - grid), later, idx)
    frames = np.lib.format.open_memmap(
        folder / "continuous.npy", "w+", dtype="uint8", shape=(count, 512, 512, 3)
    )
    with open(folder / "paints.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow("seconds state speech_index idle index mind hearing turn slot".split())
        for t, frame, *row in timeline:
            writer.writerow([round(t - start_t, 5), *row])
    with open(folder / "clock.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow("frame paint state speech_index idle index mind hearing turn slot".split())
        for j, k in enumerate(idx):
            frames[j] = timeline[k][1]
            writer.writerow([j, k, *timeline[k][2:]])
    frames.flush()
    phrase = [
        (t, idx)
        for t, frame, state, idx, clip, local, phase, hearing, turn, slot in timeline
        if turn == 3 and state == "speaking"
    ]
    pause_count = sum(idx < 0 for t, idx in phrase)
    longest_paint_gap = max(np.diff([t for t, idx in phrase]))
    # A quick audio stop can still leave the last syllable frozen on screen.
    # Measure the time to a different, actually painted recovery frame.
    interrupted = max(i for i, row in enumerate(timeline) if row[8] == 1 and row[3] >= 0)
    assert timeline[interrupted + 1][4] == "interrupt_return"
    interruption_gap = times[interrupted + 1] - times[interrupted]
    report = dict(
        n=count,
        speech=count,
        pre=0,
        resume=resume,
        audio_sha256=hashlib.sha256((folder / "continuous.wav").read_bytes()).hexdigest(),
        imposed_delay=delay,
        pause_frames=pause_count,
        longest_gap_s=longest_paint_gap,
        interruption_gap_s=interruption_gap,
        max_paint_interval_s=float(np.max(np.diff(times))),
        messages=reports,
        joins=joins,
        dropped=co.dropped,
        underruns=co.audio.underruns,
        reflection=thinking_time is not None,
        states=states,
        responses=responses,
        guest=[(k, round(t - start_t, 3)) for k, t in heard],
        trace=model.trace,
    )
    (folder / "metrics.json").write_text(json.dumps({"continuous": report}, indent=2) + "\n")
    log(
        "frames",
        count,
        "joins",
        joins,
        "dropped",
        co.dropped,
        "underruns",
        co.audio.underruns,
        "reactions",
        responses,
    )
    assert len(reports) == 6 and sum(r["interrupted"] for r in reports) == 1 and reports[1]["interrupted"]
    assert all(a for a, b in joins) and len(joins) == 6 and not co.dropped and not co.audio.underruns
    assert all(not r["missing"] for r in reports) and report["reflection"]
    assert reports[3]["parts"] >= 2 and all(e["exact"] for e in resume) and resume
    assert pause_count > 0 and longest_paint_gap < 0.2
    assert interruption_gap < 0.2, interruption_gap
    assert "anything" in reports[2]["heard"].lower()
    assert any(source == "camera" for _, _, source in responses)
    assert any(source == "prosody" for _, _, source in responses)
    assert any(name == "phrase_pause" for _, _, _, _, name, *_ in timeline)
    print("resume", resume, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="Guest audio folder created by scripts.render_listening")
    p.add_argument("folder", type=Path, help="Output directory for the recording, clock and paint traces")
    p.add_argument(
        "--delay", type=float, default=3.45, help="Simulated provider pause between sentences in seconds"
    )
    args = p.parse_args()
    run(args.root, args.folder, args.delay)
