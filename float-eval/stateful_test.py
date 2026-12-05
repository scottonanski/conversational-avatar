#!/usr/bin/env python3
"""stateful_test.py — persistent motion state across requests.

Swap stock FLOAT for StatefulFLOAT (same weights), then:
  R1 independent split_p1 -> tails recorded
  R2a control split_p2 independent
  R2b split_p2 stateful (carry from R1)
  R3 silence bridge: R1 -> 1s silence (stateful) -> split_p2 (stateful)
Measure boundary jump ratios vs normal step, TTFF, VRAM. No upstream edits.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "fast-float"))
SOULX = Path("/home/scott/Development/facial-animation-research/soulx-flashhead")
PORTRAIT = SOULX / "assets_portrait.png"
RUNS = HERE / "runs_state"
RUNS.mkdir(exist_ok=True)

from ff_test import Tap, VramPoll  # noqa: E402
from stateful_float import StatefulFLOAT, build_stateful  # noqa: F401,E402 (builder used)


def build_agent():
    from fast_float.core.inference_optimized import OptimizedInferenceAgent
    from fast_float.core.options import InferenceOptions
    from fast_float.onnx.dispatch import apply_backends
    opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
    opt.rank, opt.ngpus = 0, 1
    opt.ckpt_path = str(HERE / "checkpoints" / "float.pth")
    opt.wav2vec_model_path = str(HERE / "checkpoints" / "wav2vec2-base-960h")
    opt.audio2emotion_path = str(HERE / "checkpoints" / "wav2vec-english-speech-emotion-recognition")
    opt.optimization_mode = "none"
    opt.video_encoder = None
    agent = OptimizedInferenceAgent(opt)
    from stateful_float import build_stateful
    st = build_stateful(opt, str(HERE / "checkpoints" / "float.pth"))
    agent.G = agent.G_opt = st
    return agent


def run(agent, tag, audio, emo="S2E", carry=None, seed=15):
    if carry is not None:
        agent.G_opt._carry_state = carry
    tap = Tap()
    t0 = time.perf_counter()
    with VramPoll() as vp:
        agent.run_inference(res_video_path=None, ref_path=str(PORTRAIT),
                            audio_path=str(audio), emo=emo, nfe=10,
                            seed=seed, verbose=False, dispatcher=tap.tap)
    wall = time.perf_counter() - t0
    fr = np.concatenate([np.asarray(b) for b in tap.tap.frames]) if tap.tap.frames \
        else np.zeros((0, 512, 512, 3), np.uint8)
    mp4 = RUNS / f"st_{tag}.mp4"
    vw = cv2.VideoWriter(str(RUNS / "_t.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                         (fr.shape[2], fr.shape[1]))
    for f in fr:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(RUNS / "_t.mp4"),
                    "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(mp4)], check=True)
    (RUNS / "_t.mp4").unlink()
    tails = agent.G_opt._last_tails
    m = {"tag": tag, "frames": len(fr), "ttff_s": round(tap.tap.first - t0, 3),
         "wall_s": round(wall, 2), "vram_peak_MB": vp.peak,
         "stateful": carry is not None}
    (RUNS / f"st_metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m), flush=True)
    return mp4, tails


def bdiff(a, b):
    fa = fr_all(a)
    fb = fr_all(b)
    step = float(np.abs(fa[0].astype(float) - fa[1].astype(float)).mean())
    jump = float(np.abs(fa[-1].astype(float) - fb[0].astype(float)).mean())
    return round(jump, 3), round(step, 3), round(jump / max(step, 1e-6), 2)


def fr_all(p):
    c = cv2.VideoCapture(str(p))
    out = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        out.append(f)
    return out


if __name__ == "__main__":
    import soundfile as sf
    agent = build_agent()
    print("agent ready", flush=True)
    aud, sr = sf.read(str(SOULX / "outputs" / "speech_5s.wav"))
    h = len(aud) // 2
    p1, p2 = RUNS / "half1.wav", RUNS / "half2.wav"
    sf.write(str(p1), aud[:h], sr)
    sf.write(str(p2), aud[h:], sr)
    sil = RUNS / "gap1s.wav"
    sf.write(str(sil), np.zeros(sr, dtype=np.float32), sr)

    v1, t1 = run(agent, "p1", p1)                      # independent anchor
    v2a, _ = run(agent, "p2_indep", p2)               # control: restart
    print("boundary indep:", bdiff(v1, v2a), flush=True)
    v2b, t2 = run(agent, "p2_state", p2, carry=t1)    # stateful: R1 tail
    print("boundary stateful:", bdiff(v1, v2b), flush=True)
    cx0 = dict(t1, init_x0=True)
    v2c, _ = run(agent, "p2_statex0", p2, carry=cx0)  # + noise-seeded x0
    print("boundary stateful+x0:", bdiff(v1, v2c), flush=True)
    vs, ts = run(agent, "gap", sil, carry=t1)         # silence carries state
    v2c, _ = run(agent, "p2_bridge", p2, carry=ts)     # utterance after silence
    print("boundary silence-in:", bdiff(v1, vs), flush=True)
    print("boundary silence-out:", bdiff(vs, v2c), flush=True)
