#!/usr/bin/env python3
"""ff_test.py — minimal fast-float streaming test (no LiveKit/Docker/frontend).

Hooks FrameDispatcher directly: measures time-to-first-dispatched-frame,
delivery cadence, gaps, VRAM, and cross-request continuity. Saves streamed
frames as MP4s for human review. Eager mode (optimization_none) — no
torch.compile/TensorRT/ONNX in this pass.

Usage (with ff/ env):
  ff/bin/python ff_test.py --run A     # speech S2E, stream_only
  ff/bin/python ff_test.py --run B     # voice_emma on SAME agent (continuity)
  ff/bin/python ff_test.py --run C     # speech happy (emotion preserved?)
  ff/bin/python ff_test.py --all
"""
import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FF = HERE / "fast-float"
sys.path.insert(0, str(FF))
SOULX = Path("/home/scott/Development/facial-animation-research/soulx-flashhead")
PORTRAIT = SOULX / "assets_portrait.png"
RUNS = HERE / "runs_ff"
RUNS.mkdir(exist_ok=True)


class Tap:
    def __init__(self):
        from fast_float.streaming.dispatcher import FrameDispatcher

        disp = FrameDispatcher

        class T(disp):
            def __init__(t):
                super().__init__()
                t.t0, t.first, t.batches, t.frames = None, None, [], []
                t.gaps, t.errors = [], []

            def open(t, meta):
                t.t0 = time.perf_counter()

            def dispatch(t, idx, frames, pts_ms):
                now = time.perf_counter()
                if t.first is None:
                    t.first = now
                arr = np.asarray(frames)
                t.batches.append((now, idx, arr.shape[0], pts_ms))
                t.frames.append(arr.copy())

            def gap(t, s, e, reason):
                t.gaps.append((s, e, reason))

            def error(t, exc):
                t.errors.append(repr(exc))

            def close(t):
                t.t_end = time.perf_counter()

        self.tap = T()

    @property
    def ttff(self):
        return None if self.tap.first is None else self.tap.first - self.tap.t0


class VramPoll:
    def __init__(self):
        self.peak, self._stop = 0, False

    def _loop(self):
        while not self._stop:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True,
                                   text=True, timeout=5).stdout.strip()
                self.peak = max(self.peak, int(o.split()[0]))
            except Exception:
                pass
            time.sleep(0.2)

    def __enter__(self):
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join(timeout=2)


AGENT = None


def get_agent():
    global AGENT
    if AGENT is not None:
        return AGENT
    from fast_float.core.inference_optimized import OptimizedInferenceAgent
    from fast_float.core.options import InferenceOptions
    opt, _ = InferenceOptions().initialize(
        argparse.ArgumentParser()).parse_known_args([])
    opt.rank, opt.ngpus = 0, 1
    opt.ckpt_path = str(HERE / "checkpoints" / "float.pth")
    opt.wav2vec_model_path = str(HERE / "checkpoints" / "wav2vec2-base-960h")
    opt.audio2emotion_path = str(HERE / "checkpoints" /
                                 "wav2vec-english-speech-emotion-recognition")
    opt.optimization_mode = "none"
    opt.video_encoder = None
    t = time.perf_counter()
    AGENT = OptimizedInferenceAgent(opt)
    AGENT._load_s = round(time.perf_counter() - t, 2)
    return AGENT


def run(tag, audio, emo="S2E", seed=15):
    import json
    agent = get_agent()
    tap = Tap()
    t_start = time.perf_counter()
    t_request = t_start
    with VramPoll() as vp:
        out = agent.run_inference(res_video_path=None, ref_path=str(PORTRAIT),
                                  audio_path=str(audio), emo=emo, nfe=10,
                                  seed=seed, verbose=False, dispatcher=tap.tap)
    wall = time.perf_counter() - t_start
    fr = np.concatenate(tap.tap.frames, 0) if tap.tap.frames else np.zeros((0, 512, 512, 3), np.uint8)
    mp4 = RUNS / f"ff_{tag}.mp4"
    vw = cv2.VideoWriter(str(RUNS / "_t.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                         (fr.shape[2], fr.shape[1]))
    for f in fr:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(RUNS / "_t.mp4"),
                    "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(mp4)], check=True)
    (RUNS / "_t.mp4").unlink()
    n = len(fr)
    first, last = tap.tap.batches[0][0], tap.tap.batches[-1][0]
    cum, curve = 0, {}
    for (now, idx, cnt, pts) in tap.tap.batches:
        cum += cnt
        for mark in (12, 25, 50, 100, 125):
            if mark not in curve and cum >= mark:
                curve[f"t_{mark}f_s"] = round(now - t_request, 3)
    (RUNS / f"ff_batches_{tag}.json").write_text(json.dumps(
        [{"t": round(t - t_request, 3), "idx": i, "n": c} for (t, i, c, _) in tap.tap.batches]))
    m = {"utterance": tag, "frames": n,
         "ttff_request_s": round(tap.tap.first - t_request, 3),
         "ttff_dispatch_s": round(tap.ttff, 3),
         "dispatch_fps": round(n / max(1e-6, last - first), 1),
         "total_wall_s": round(wall, 2), "vram_peak_MB": vp.peak,
         "gaps": tap.tap.gaps, "errors": tap.tap.errors,
         "arrival_curve": curve,
         "agent_load_s": getattr(agent, "_load_s", None)}
    (RUNS / f"ff_metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    jobs = {"A": ("speech_s2e", SOULX / "outputs" / "speech_5s.wav", "S2E"),
            "B": ("voice_emma", SOULX / "outputs" / "voice_bf_emma.wav", "S2E"),
            "C": ("speech_happy", SOULX / "outputs" / "speech_5s.wav", "happy"),
            "D": ("silence", SOULX / "outputs" / "silence_5s.wav", "S2E")}
    for k in ([a.run] if not a.all else ["A", "B", "C"]):
        if k == "E":
            pass
        else:
            tag, aud, emo = jobs[k]
            run(tag, aud, emo)
    if a.all or a.run == "E":
        # E: split-utterance continuity — one 5s clip as two sequential requests
        import soundfile as sf
        aud, sr = sf.read(str(SOULX / "outputs" / "speech_5s.wav"))
        h = len(aud) // 2
        p1, p2 = RUNS / "split1.wav", RUNS / "split2.wav"
        sf.write(str(p1), aud[:h], sr)
        sf.write(str(p2), aud[h:], sr)
        m1 = run("split_p1", p1)
        m2 = run("split_p2", p2)
        import cv2 as _cv
        def _all_frames(path):
            c = _cv.VideoCapture(str(path))
            fr = []
            while True:
                ok, f = c.read()
                if not ok:
                    break
                fr.append(f)
            c.release()
            return fr
        f1 = _all_frames(RUNS / "ff_split_p1.mp4")
        f2 = _all_frames(RUNS / "ff_split_p2.mp4")
        import numpy as _np
        jump = float(_np.abs(f1[-1].astype(float) - f2[0].astype(float)).mean())
        step = float(_np.abs(f1[0].astype(float) - f1[1].astype(float)).mean())
        print(json.dumps({"boundary_jump": round(jump, 3),
                          "normal_step": round(step, 3),
                          "ratio": round(jump / max(step, 1e-6), 2)}, indent=2))
