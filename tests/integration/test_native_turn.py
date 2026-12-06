"""Native Qt and PortAudio turnover check using the standalone probe's exact WAV.

Run after tests.integration.float_window_probe, with a desktop and microphone/output devices.
The review clip samples the face widget and muxes the original fixture audio.
It does not measure physical display or audible output timing.
"""
import json
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMainWindow

from tests.integration.float_window_probe import save_review
from app import main as app


def main():
    import os
    import time

    import numpy as np
    import soundfile as sf

    review = app.BASE / "runs_state" / "window_probe"
    wav = review / "kokoro.wav"
    reference = np.load(review / "whole_frames.npy", mmap_mode="r")
    expected_samples = sf.info(wav).frames
    os.environ["AVATAR_PRESENTATION_PROFILE"] = "1"
    coordinator = app.Coordinator(hands_free=False)
    observed = {}
    submitted = {}
    failure = []
    cancel_at = int(os.getenv("AVATAR_NATIVE_CANCEL_SLOT", "0"))
    interrupted = {}
    recovery = {}
    report = os.getenv("AVATAR_NATIVE_REPORT", "native_turn.json")

    def main_window():
        return next(w for w in QApplication.topLevelWidgets() if isinstance(w, QMainWindow))

    def submit_and_watch():
        window = main_window()
        entry = window.findChild(QLineEdit)
        if not observed and coordinator.state == "listening" and coordinator._sil_seq:
            entry.setText("Please bring the bright blue paper. Then take a breath.")
            entry.returnPressed.emit()
            assert coordinator._turn is not None
            observed["turn_id"] = coordinator._turn.id
            observed["initial_capture"] = coordinator.audio.frames_captured
        if cancel_at:
            painted = coordinator._painted
            if (not interrupted and coordinator.state == "speaking" and painted is not None
                    and painted[1] is coordinator._turn.motion_track and painted[2] >= cancel_at):
                turn = coordinator._turn
                interrupted.update(painted=painted, request=turn.player.request,
                                   time=time.perf_counter())
                coordinator.cancel_turn()
                held, _, _ = coordinator.current_frame()
                assert held is painted[0]
                assert coordinator.chat.history[-1]["content"] == "[response interrupted]"
            if recovery and "carry" in interrupted:
                old = interrupted["painted"]
                painted = recovery["painted"]
                expected = old[1].at(old[2])
                for key in ("prev_x", "prev_wa", "seam"):
                    assert interrupted["carry"][key].equal(expected[key]), key
                request = interrupted["request"]
                assert painted[1] is not old[1]
                assert request.cancelled and request.consumed < request.total
                observed.update(cancelled_painted_slot=old[2], first_recovered_idle_slot=painted[2],
                                pcm_submitted_at_cancel=request.consumed,
                                recovery_paint_ms=round((recovery["time"] - interrupted["time"])
                                                        * 1000, 1),
                                carry_matches_cancelled_paint=True,
                                recovery_rgb_step=round(float(np.abs(
                                    painted[0].astype(np.float32) - old[0]).mean()), 3))
                (review / report).write_text(json.dumps(observed, indent=2))
                print(json.dumps(observed, indent=2), flush=True)
                timer.stop()
                window.close()
            return
        if observed and coordinator.state == "listening" and coordinator._turn is None:
            assert submitted, tuple(coordinator.transcript)
            output = [submitted[min(submitted)]]
            for i in range(1, len(reference)):
                output.append(submitted.get(i, output[-1]))
            save_review(review, "live_widget" if report == "native_turn.json" else
                        Path(report).stem + "_widget", output, wav)
            observed["gui_submitted_slots"] = len(submitted)
            observed["mean_rgb_frame_difference"] = round(float(np.mean([
                np.abs(a.astype(np.float32) - b).mean()
                for a, b in zip(observed.pop("live_frames"), reference)
            ])), 3)
            assert observed["played_samples"] == expected_samples, observed
            assert observed["history_committed"], observed
            assert observed["capture_samples_during_speech"] > 0, observed
            observed["gui_skipped_slots"] = len(reference) - len(submitted)
            observed["presentation"] = coordinator.presentation_profile.summary()
            (review / report).write_text(json.dumps(observed, indent=2))
            assert len(submitted) == len(reference), observed
            assert observed["presentation"]["painted_slots"] == len(reference), observed
            print(json.dumps(observed, indent=2), flush=True)
            timer.stop()
            window.close()

    def watch():
        try:
            submit_and_watch()
        except Exception as exc:
            failure.append(exc)
            timer.stop()
            QApplication.closeAllWindows()

    def mark_presented():
        original_mark()
        index = coordinator._last_idx
        turn = coordinator._turn
        if index in submitted:
            return
        window = main_window()
        widget = window.findChild(QLabel, "avatar-face")
        image = widget.pixmap().toImage().convertToFormat(QImage.Format.Format_RGB888)
        rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
        submitted[index] = rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()
        if "capture_at_playback" not in observed:
            observed["frames"] = len(turn.frames)
            assert len(turn.frames) == len(reference)
            observed["capture_at_playback"] = coordinator.audio.frames_captured
            observed["underruns_at_playback"] = coordinator.audio.underruns
            observed["gui_onset_s"] = coordinator.turn_latencies[-1]
            assert turn.player.dac_start_monotonic is not None
            observed["dac_start_session_s"] = round(
                turn.player.dac_start_monotonic - coordinator._clock_start, 6)
            observed["dac_clock_read_uncertainty_ms"] = round(
                turn.player.clock_read_uncertainty * 1000, 4)

    def mark_painted(candidate):
        original_paint(candidate)
        if interrupted and not recovery and candidate is not None:
            if candidate[1] is not interrupted["painted"][1]:
                recovery.update(painted=candidate, time=time.perf_counter())

    def render_frames(engine, *args, **kwargs):
        if interrupted and "carry" not in interrupted and kwargs["limit"] == 25:
            interrupted["carry"] = kwargs["carry"]
        return original_render(engine, *args, **kwargs)

    def current_frame():
        turn = coordinator._turn
        result = original_frame()
        if result[1] == "speaking-tail":
            observed["live_frames"] = turn.frames
            observed["played_samples"] = turn.player.request.consumed
            observed["playback_wall_s"] = round(time.perf_counter() - turn.player.t0, 3)
            observed["playback_underruns"] = (
                coordinator.audio.underruns - observed["underruns_at_playback"])
            observed["history_committed"] = coordinator.chat.history[-1]["content"] == turn.reply
            observed["capture_samples_during_speech"] = (
                coordinator.audio.frames_captured - observed["capture_at_playback"])
        return result

    def start():
        original_start()
        timer.timeout.connect(watch)
        timer.start(50)

    def timeout():
        failure.append(RuntimeError(f"native turn timed out: {coordinator.state}"))
        QApplication.closeAllWindows()

    from app.animation.visual import VisualEngine

    original_render = VisualEngine.render_frames
    original_paint = coordinator.mark_painted
    original_start = coordinator.start
    original_mark = coordinator.mark_presented
    original_frame = coordinator.current_frame

    # Create the timer after main_ui has created its QApplication.
    def start_with_timer():
        nonlocal timer
        timer = QTimer(QApplication.instance())
        QTimer.singleShot(75_000, timeout)
        start()

    timer = None
    with patch.object(app, "Coordinator", return_value=coordinator), \
         patch.object(coordinator.A, "synthesize", return_value=(wav, "matched Kokoro fixture")), \
         patch.object(coordinator, "start", side_effect=start_with_timer), \
         patch.object(VisualEngine, "render_frames", render_frames), \
         patch.object(coordinator, "mark_painted", side_effect=mark_painted), \
         patch.object(coordinator, "current_frame", side_effect=current_frame), \
         patch.object(coordinator, "mark_presented", side_effect=mark_presented):
        try:
            app.main_ui()
        except SystemExit as exc:
            if exc.code:
                raise
    if failure:
        raise failure[0]
    assert submitted


if __name__ == "__main__":
    main()
