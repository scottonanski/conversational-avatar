"""Native Qt and PortAudio turnover check using the standalone probe's exact WAV.

Run after float_window_probe.py, with a desktop and microphone/output devices.
The review clip samples the face widget and muxes the original fixture audio.
It does not measure physical display or audible output timing.
"""
import json
from unittest.mock import patch

from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMainWindow

from float_window_probe import save_review
from live import app


def main():
    import time

    import numpy as np
    import soundfile as sf

    review = app.BASE / "runs_state" / "window_probe"
    wav = review / "kokoro.wav"
    reference = np.load(review / "whole_frames.npy", mmap_mode="r")
    expected_samples = sf.info(wav).frames
    coordinator = app.Coordinator()
    observed = {}
    submitted = {}
    failure = []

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
        if observed and coordinator.state == "listening" and coordinator._turn is None:
            assert submitted, tuple(coordinator.transcript)
            output = [submitted[min(submitted)]]
            for i in range(1, len(reference)):
                output.append(submitted.get(i, output[-1]))
            save_review(review, "live_widget", output, wav)
            observed["gui_submitted_slots"] = len(submitted)
            observed["mean_rgb_frame_difference"] = round(float(np.mean([
                np.abs(a.astype(np.float32) - b).mean()
                for a, b in zip(observed.pop("live_frames"), reference)
            ])), 3)
            assert observed["played_samples"] == expected_samples, observed
            assert observed["history_committed"], observed
            assert observed["capture_samples_during_speech"] > 0, observed
            observed["gui_skipped_slots"] = len(reference) - len(submitted)
            (review / "native_turn.json").write_text(json.dumps(observed, indent=2))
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
