"""Opt-in native conversation smoke test. Run with a desktop and local models.

Audio enters the real USB/PipeWire route. The interrupting utterance is mixed in
after echo cancellation to make its timing and wording reproducible.
"""
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLineEdit, QMainWindow
from scipy.signal import resample_poly

from app import main as app
from app.audio import audio


def main():
    os.environ.setdefault("KATE_LAUNCH_BACKEND", "ollama")
    os.environ["AVATAR_ECHO_CANCEL"] = "1"
    co = app.Coordinator()
    with TemporaryDirectory() as directory:
        fixture_path = Path(directory) / "utterance.wav"
        fixture_audio = audio.AudioSystem()
        try:
            generated, detail = fixture_audio.synthesize(
                "Please bring the bright blue paper. Then take a breath.", fixture_path)
            assert generated is not None, detail
            fixture, rate = sf.read(generated, dtype="float32")
        finally:
            fixture_audio.close_synthesis()
    assert rate == 24000
    fixture = resample_poly(fixture, 2, 3)
    # Remove leading synthesis silence so the clock measures the utterance onset.
    fixture = fixture[max(0, np.flatnonzero(np.abs(fixture) > .01)[0] - 128):]
    final_voiced_sample = int(np.flatnonzero(np.abs(fixture) > .01)[-1])
    final_voiced_callback = None
    ink = defaultdict(set)
    motion_paints = defaultdict(list)
    paint_gaps = defaultdict(list)
    requests = {}
    failures = []
    kokoro_pids = set()
    injection_at = cancelled_at = None
    cursor = 0
    first_frame = {}
    completed = {}
    first_turn = interrupt_turn = followup_turn = None
    interrupted_samples = None
    buffered_stop_ms = None
    last_paint = None
    start = co.start
    mark_painted = co.mark_painted
    capture = audio.AudioSystem._capture

    def inject(system, samples):
        nonlocal cursor, final_voiced_callback
        if injection_at is not None and cursor < len(fixture):
            length = min(len(samples), len(fixture) - cursor)
            if cursor <= final_voiced_sample < cursor + length:
                final_voiced_callback = time.perf_counter()
            samples = samples.copy()
            samples[:length] += fixture[cursor:cursor + length]
            cursor += length
        capture(system, samples)

    def record_paint(candidate):
        nonlocal last_paint
        mark_painted(candidate)
        now = time.perf_counter()
        if candidate is not None:
            motion_paints[co.state].append(now)
            if last_paint is not None:
                paint_gaps[co.state].append(now - last_paint)
            last_paint = now
        if co.state == "speaking" and candidate is not None:
            turn = co._turn
            requests[turn.id] = turn.player.request
            kokoro_pids.add(co.audio._kokoro.process.pid)
            frame, track, _ = candidate
            if track is turn.motion_track or any(track is part[3] for part in turn.parts):
                ink[turn.id].add(id(frame))
                first_frame.setdefault(turn.id, now - turn.start)

    def submit(window, text):
        entry = window.findChild(QLineEdit)
        entry.setText(text)
        entry.returnPressed.emit()
        assert co._turn is not None
        return co._turn

    def playback_metrics(turn):
        request = requests[turn.id]
        segments = list(request.dac_segments)
        gaps = [b[0] - a[0] - (a[2] - a[1]) / co.audio.out_sr
                for a, b in zip(segments, segments[1:])]
        return {
            "sentences": len(turn.parts),
            "reply": turn.reply,
            "first_paint_s": round(first_frame[turn.id], 3),
            "painted": len(ink[turn.id].intersection(map(id, turn.frames))),
            "expected": len({id(frame) for frame in turn.frames}),
            "pcm_samples": request.consumed,
            "largest_dac_gap_ms": round(max(gaps, default=0) * 1000, 1),
        }

    def advance():
        nonlocal first_turn, interrupt_turn, followup_turn, injection_at, cancelled_at
        nonlocal interrupted_samples, buffered_stop_ms
        window = next(w for w in QApplication.topLevelWidgets() if isinstance(w, QMainWindow))
        if first_turn is None:
            if co.state == "listening" and len(motion_paints["listening"]) >= 15:
                assert co.audio.echo_route is not None, co.audio_status
                first_turn = submit(window, "Repeat exactly these two sentences: "
                                    "Please bring the bright blue paper. "
                                    "Then place it beside the window.")
            return
        if interrupt_turn is None and co.state == "listening":
            completed["normal"] = playback_metrics(first_turn)
            assert completed["normal"]["reply"] and completed["normal"]["pcm_samples"] > 0, completed
            assert completed["normal"]["painted"] == completed["normal"]["expected"], completed
            assert co.chat.history[-1]["content"] == first_turn.reply
            interrupt_turn = submit(window, "Say two full sentences about how rain helps a garden.")
            return
        if interrupt_turn is not None and injection_at is None and co.state == "speaking":
            assert co._turn is interrupt_turn
            if co._last_idx >= 10:
                injection_at = time.perf_counter()
        if injection_at is None:
            return
        request = requests[interrupt_turn.id]
        if request.cancelled and cancelled_at is None:
            cancelled_at = time.perf_counter()
            assert request.consumed < request.total
            interrupted_samples = [request.consumed, request.total]
            buffered_stop_ms = max(0, request.dac_end - co.audio._out_stream.time) * 1000
        if cancelled_at is not None and co._turn not in (None, interrupt_turn):
            followup_turn = co._turn
        if followup_turn is not None and co.state == "listening":
            completed["followup"] = playback_metrics(followup_turn)
            assert "blue paper" in followup_turn.text.lower(), list(co.transcript)
            assert completed["followup"]["painted"] == completed["followup"]["expected"], completed
            assert len(kokoro_pids) == 1, kokoro_pids
            assert co.chat.history[-3]["content"] == "[response interrupted]", co.chat.history
            result = {
                **completed,
                "last_voiced_callback_to_followup_turn_s": round(
                    followup_turn.start - final_voiced_callback, 4),
                "interruption_to_stop_request_ms": round((cancelled_at - injection_at) * 1000, 1),
                "estimated_pcm_buffer_after_stop_ms": round(buffered_stop_ms, 1),
                "interrupted_pcm_submitted_over_total": interrupted_samples,
                "transcribed": followup_turn.text,
                "echo_cancel_capture_samples": co.audio.frames_captured - cursor,
                "avatar_rss_mib": app.rss_mb(),
                "gpu_mib_at_visual_startup": co.vis.vram_at_startup_mb,
                "peak_gpu_mib_observed_during_render": co.vis.vram_peak,
                "portaudio_underruns": co.audio.underruns,
                "kokoro_processes_observed": len(kokoro_pids),
                "motion_paints_by_state": {k: len(v) for k, v in motion_paints.items()},
                "largest_gap_before_paint_ms": {k: round(max(v) * 1000, 1)
                                                for k, v in paint_gaps.items()},
            }
            print(json.dumps(result, indent=2), flush=True)
            timer.stop()
            window.close()

    def watch():
        try:
            advance()
        except Exception as exc:
            failures.append(exc)
            timer.stop()
            QApplication.closeAllWindows()

    def timeout():
        failures.append(RuntimeError(f"native conversation timed out: {co.state}, {list(co.transcript)}"))
        QApplication.closeAllWindows()

    def start_with_timer():
        nonlocal timer
        start()
        timer = QTimer(QApplication.instance())
        timer.timeout.connect(watch)
        timer.start(10)
        QTimer.singleShot(100_000, timeout)

    timer = None
    with patch.object(app, "Coordinator", return_value=co), \
         patch.object(co, "start", side_effect=start_with_timer), \
         patch.object(co, "mark_painted", side_effect=record_paint), \
         patch.object(audio.AudioSystem, "_capture", inject):
        try:
            app.main_ui()
        except SystemExit as exc:
            if exc.code:
                raise
    if failures:
        raise failures[0]
    assert followup_turn is not None and completed.get("followup")


if __name__ == "__main__":
    main()
