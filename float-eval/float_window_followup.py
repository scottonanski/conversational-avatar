"""Measure the 400 ms FLOAT candidate against matched whole-utterance controls."""
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import CancelledError
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
FACE_PROJECT = ROOT.parent / "facial-animation"
DIRECTORY = ROOT / "runs_state" / "window_followup"
FPS = 25


def mouth_series(video):
    """Estimate lip opening normalized by mouth width on decoded review frames."""
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(FACE_PROJECT / "models" / "face_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO)
    capture = cv2.VideoCapture(str(video))
    openings = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        while (result := capture.read())[0]:
            rgb = cv2.cvtColor(result[1], cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            faces = landmarker.detect_for_video(image, len(openings) * 40).face_landmarks
            if not faces:
                openings.append(None)
                continue
            face = faces[0]

            def distance(a, b):
                return math.hypot(face[a].x - face[b].x, face[a].y - face[b].y)

            openings.append(distance(13, 14) / distance(61, 291))
    capture.release()
    return openings


def mouth_comparison(reference, candidate, seams):
    a, b = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(valid) < 10:
        return {"matched_landmark_frames": int(valid.sum())}
    correlations = []
    for lag in range(-5, 6):
        x = a[max(0, -lag):len(a) - max(0, lag)]
        y = b[max(0, lag):len(b) - max(0, -lag)]
        both = np.isfinite(x) & np.isfinite(y)
        correlations.append((float(np.corrcoef(x[both], y[both])[0, 1]), lag))
    correlation, lag = max(correlations)
    return {
        "matched_landmark_frames": int(valid.sum()),
        "mouth_opening_mae": round(float(np.mean(np.abs(a[valid] - b[valid]))), 4),
        "mouth_opening_zero_lag_r": round(correlations[5][0], 3),
        "mouth_opening_best_r": round(correlation, 3),
        "candidate_best_lag_ms": lag * 40,
        "candidate_median_mouth_step_at_seams": round(float(np.nanmedian(
            [abs(b[i] - b[i - 1]) for i in seams])), 4),
        "whole_median_mouth_step_at_same_seams": round(float(np.nanmedian(
            [abs(a[i] - a[i - 1]) for i in seams])), 4),
    }


def contention_probe(engine, idle, speech):
    """Time a 400 ms speech window while cancelling an active idle render."""
    trials = []
    original = engine.agent.run_inference
    for delay in (0, .1, .2):
        idle_entered = threading.Event()
        idle_cancel = threading.Event()
        speech_entered = []
        errors = []

        def invoke(*args, **kwargs):
            if kwargs["audio_path"] == str(idle):
                idle_entered.set()
            else:
                speech_entered.append(time.perf_counter())
            return original(*args, **kwargs)

        def render_idle():
            try:
                engine.render_frames(idle, limit=25, cancel=idle_cancel, track_motion=True)
            except CancelledError:
                pass
            except Exception as exc:
                errors.append(exc)
                idle_entered.set()

        with patch.object(engine.agent, "run_inference", invoke):
            worker = threading.Thread(target=render_idle)
            worker.start()
            try:
                assert idle_entered.wait(5)
                time.sleep(delay)
                started = time.perf_counter()
                idle_cancel.set()
                engine.render_frames(speech, limit=10, cancel=threading.Event(), track_motion=True)
                wall = time.perf_counter() - started
            finally:
                idle_cancel.set()
                worker.join(10)
            assert not worker.is_alive() and not errors, errors
        trials.append({"idle_preemption_delay_ms": round(delay * 1000),
                       "speech_inference_wait_ms": round((speech_entered[0] - started) * 1000, 1),
                       "speech_window_ready_ms": round(wall * 1000, 1),
                       "missed_400ms": wall > .4})
    return trials


def main():
    import soundfile as sf
    from float_window_probe import save_review
    from live.audio import expected_video_frames, synthesize
    from live.visual import VisualEngine

    DIRECTORY.mkdir(parents=True, exist_ok=True)
    engine = VisualEngine()
    cancel = threading.Event()
    sample_path = DIRECTORY / "_window.wav"
    idle = DIRECTORY / "_idle.wav"
    sf.write(idle, np.zeros(16000, dtype=np.float32), 16000)
    engine.render_frames(idle, limit=25, cancel=cancel)  # warm up the resident model
    fixture = ROOT / "runs_state" / "window_probe" / "kokoro.wav"
    inputs = [("blue_paper", fixture)]
    for name, line in (
        ("stops", "Pack two black clips. Put both by the door. Keep the big box closed."),
        ("pauses", "Mm, let me think. A quiet room, then a laugh. Really? Yes, absolutely."),
    ):
        wav, status = synthesize(line, DIRECTORY / f"{name}.wav")
        assert wav is not None, status
        inputs.append((name, wav))

    def landmarks(name):
        result = subprocess.run(
            [str(FACE_PROJECT / "venv" / "bin" / "python"), __file__, "--landmarks",
             str(DIRECTORY / f"{name}.mp4")], text=True, stdout=subprocess.PIPE, check=True)
        return json.loads(result.stdout)

    reports = []
    for name, wav in inputs:
        pcm, sr = sf.read(wav, dtype="float32")
        stride = sr // FPS
        length = expected_video_frames(wav)
        original, _, whole_wall, _ = engine.render_frames(wav, limit=length, cancel=cancel)
        save_review(DIRECTORY, f"{name}_whole", original, wav)
        reference = landmarks(f"{name}_whole")
        for lookahead in (0, 4):
            frames, timing, seams = [], [], []
            carry = None
            for start in range(0, length, 10):
                end = min(length, start + 10)
                right = min(length, end + lookahead)
                before = time.perf_counter()
                sf.write(sample_path, pcm[start * stride:right * stride], sr)
                generated, _, _, track = engine.render_frames(
                    sample_path, limit=right - start, cancel=cancel, carry=carry, track_motion=True)
                timing.append(time.perf_counter() - before)
                retained = end - start
                # Lookahead frames are discarded, including their motion history.
                carry = track.at(retained - 1)
                frames.extend(generated[:retained])
                if start:
                    seams.append(start)
            assert len(frames) == len(original)
            variant = f"{name}_400_plus_{lookahead * 40}"
            save_review(DIRECTORY, variant, frames, wav)

            def seam_rgb(sequence):
                return [float(np.abs(sequence[i].astype(np.float32) - sequence[i - 1]).mean())
                        for i in seams]

            idle_samples = []
            for _ in range(3):
                _, _, wall, _ = engine.render_frames(idle, limit=25, cancel=cancel, track_motion=True)
                idle_samples.append(wall)
            report = {"utterance": name, "frames": length, "window_ms": 400,
                      "right_context_ms": lookahead * 40, "whole_wall_s": round(whole_wall, 3),
                      "compute_rtf": round(sum(timing) / (length / FPS), 3),
                      "window_ms_p95": round(float(np.percentile(timing, 95)) * 1000, 1),
                      "window_ms_max": round(max(timing) * 1000, 1),
                      "windows_over_400ms": sum(t > .4 for t in timing),
                      "idle_render_ms_observed": [round(t * 1000, 1) for t in idle_samples],
                      "whole_median_rgb_step_at_seams": round(float(np.median(seam_rgb(original))), 3),
                      "candidate_median_rgb_step_at_seams": round(float(np.median(seam_rgb(frames))), 3)}
            report.update(mouth_comparison(reference, landmarks(variant), seams))
            reports.append(report)
            print(json.dumps(report), flush=True)
    (DIRECTORY / "results.json").write_text(json.dumps(reports, indent=2))
    pcm, sr = sf.read(fixture, dtype="float32")
    sf.write(sample_path, pcm[:sr * 10 // FPS], sr)
    trials = contention_probe(engine, idle, sample_path)
    (DIRECTORY / "contention.json").write_text(json.dumps(trials, indent=2))
    print(json.dumps({"contention": trials}), flush=True)
    sample_path.unlink()
    idle.unlink()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--landmarks":
        print(json.dumps(mouth_series(sys.argv[2])))
    else:
        main()
