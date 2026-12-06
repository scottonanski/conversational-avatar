"""Isolated FLOAT probe. Run with .venv/bin/python -m tests.integration.float_window_probe.

Produces matched videos and timing data under runs_state/window_probe.
Uses the existing production model and inference settings without patching them.
"""
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from app.audio.audio import expected_video_frames, synthesize
from tests.integration.test_stateful_boundary import BASE, PORTRAIT, build_agent
from fast_float.streaming.dispatcher import FrameDispatcher


def render(agent, wav, carry=None):
    frames = {}
    start = time.perf_counter()
    first = None

    class Tap(FrameDispatcher):
        def dispatch(self, index, batch, pts_ms):
            nonlocal first
            if first is None:
                first = time.perf_counter() - start
            for offset, image in enumerate(batch):
                frames[index + offset] = image.copy()

    tap = Tap()
    model = agent.G_opt
    model._carry_state = carry
    try:
        agent.run_inference(None, str(PORTRAIT), str(wav), seed=15, verbose=False,
                            dispatcher=tap)
    finally:
        tap.shutdown(timeout=10)
    assert sorted(frames) == list(range(len(frames))) and first is not None
    return [frames[i] for i in range(len(frames))], model._last_tails, first, time.perf_counter() - start


def save_review(directory, name, frames, wav):
    height, width = frames[0].shape[:2]
    silent = directory / "_silent.mp4"
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                             (width, height))
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(silent),
                    "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(directory / f"{name}.mp4")],
                   check=True)
    silent.unlink()


def main():
    directory = BASE / "runs_state" / "window_probe"
    directory.mkdir(parents=True, exist_ok=True)
    wav = directory / "kokoro.wav"
    out, detail = synthesize("Please bring the bright blue paper. Then take a breath.", wav)
    assert out is not None, detail
    pcm, sr = sf.read(wav, dtype="float32")
    assert sr == 24000
    frame_samples = sr // 25
    agent = build_agent()
    whole, _, first, wall = render(agent, wav)
    checks = [{"source": "Kokoro", "samples": len(pcm),
               "expected": expected_video_frames(wav), "actual": len(whole)}]
    sample_path = directory / "_window.wav"
    for offset in (-1, 0, 1):
        samples = 21 * frame_samples + offset
        sf.write(sample_path, pcm[:samples], sr)
        actual, _, _, _ = render(agent, sample_path)
        checks.append({"source": "Kokoro crop", "samples": samples,
                       "expected": expected_video_frames(sample_path), "actual": len(actual)})
    for check in checks:
        print("frame contract", check, flush=True)
    save_review(directory, "whole", whole, wav)
    np.save(directory / "whole_frames.npy", np.stack(whole))

    results = []
    reference_steps = [float(np.abs(a.astype(np.float32) - b).mean())
                       for a, b in zip(whole, whole[1:])]
    configurations = (
        ("carry", 0, 0), ("reset", 0, 0), ("reset", 5, 0),
        ("reset", 0, 5), ("reset", 5, 5),
    )
    for size in (5, 10, 20, 25, 50):
        for mode, history, lookahead in configurations:
            frames, timings, joins = [], [], []
            carry = None
            for start in range(0, len(whole), size):
                end = min(start + size, len(whole))
                left = max(0, start - history)
                right = min(len(whole), end + lookahead)
                sf.write(sample_path, pcm[left * frame_samples:right * frame_samples], sr)
                generated, next_carry, ttff, wall = render(agent, sample_path, carry)
                carry = next_carry if mode == "carry" else None
                joins.append(len(frames))
                frames.extend(generated[start-left:end-left])
                timings.append((ttff, wall, (end-start)/25))
            assert len(frames) == len(whole)
            steps = [float(np.abs(a.astype(np.float32) - b).mean())
                     for a, b in zip(frames, frames[1:])]
            seams = [steps[i - 1] for i in joins[1:]]
            result = dict(window_ms=40*size, motion=mode, history_ms=40*history,
                          lookahead_ms=40*lookahead, first_audio_ms=40*(size + lookahead),
                          first_wall_s=round(timings[0][1], 3),
                          compute_rtf=round(sum(t[1] for t in timings) /
                                            sum(t[2] for t in timings), 3),
                          median_step=round(float(np.median(steps)), 3),
                          median_seam=round(float(np.median(seams)), 3),
                          whole_median_at_same_seams=round(float(np.median(
                              [reference_steps[i - 1] for i in joins[1:]])), 3))
            print("window", result, flush=True)
            results.append(result)
            save_review(directory, f"window_{40*size}_{mode}_{40*history}_{40*lookahead}", frames, wav)
    sample_path.unlink()
    (directory / "results.json").write_text(json.dumps(
        {"frame_contract": checks, "whole_ttff_s": first, "windows": results}, indent=2))
    assert len(whole) == math.ceil(len(pcm)*25/sr)
    assert all(check["expected"] == check["actual"] for check in checks)


if __name__ == "__main__":
    main()
