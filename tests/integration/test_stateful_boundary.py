#!/usr/bin/env python3
"""test_stateful_boundary.py — short final chunks must not break carry.

Reproduces the 59-vs-60 failure: when a request's final generation chunk
is trimmed to <10 frames (or <2 for the seam), the old code stored a short
tail and the NEXT request blew up in the ODE solver.

Cases (25 fps): T=51 (chunks 50+1), T=55 (50+5), T=5 (single 5-frame
chunk), each run WITH carry from the previous request. Asserts:
  * no exception,
  * frames delivered == expected T,
  * _last_tails shapes exactly [B,10] / [B,10] / [B,2] after every request.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "third_party/fast-float"))

from app.animation.visual import PORTRAIT  # noqa: E402,F401 (used by the research probe)
from app.animation.stateful_float import build_stateful  # noqa: E402


def build_agent():
    from fast_float.core.inference_optimized import OptimizedInferenceAgent
    from fast_float.core.options import InferenceOptions
    opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
    opt.rank, opt.ngpus = 0, 1
    opt.ckpt_path = str(BASE / "models/float" / "float.pth")
    opt.wav2vec_model_path = str(BASE / "models/float" / "wav2vec2-base-960h")
    opt.audio2emotion_path = str(BASE / "models/float" / "wav2vec-english-speech-emotion-recognition")
    opt.optimization_mode = "none"
    opt.video_encoder = None
    agent = OptimizedInferenceAgent(opt)
    st = build_stateful(opt, str(BASE / "models/float" / "float.pth"))
    agent.G = agent.G_opt = st
    return agent


class Counter:
    def __init__(self):
        from fast_float.streaming.dispatcher import FrameDispatcher

        class T(FrameDispatcher):
            def __init__(t):
                super().__init__()
                t.n = 0

            def dispatch(t, idx, frames, pts_ms):
                t.n += int(np.asarray(frames).shape[0])

            def close(t):
                pass

        self.tap = T()


def run(agent, tag, wav, carry=None, emo="S2E"):
    if carry is not None:
        agent.G_opt._carry_state = carry
    tap = Counter()
    t0 = time.perf_counter()
    agent.run_inference(res_video_path=None, ref_path=str(PORTRAIT),
                        audio_path=str(wav), emo=emo, nfe=10,
                        seed=15, verbose=False, dispatcher=tap.tap)
    wall = time.perf_counter() - t0
    tails = agent.G_opt._last_tails
    return tap.tap.n, tails, wall


def silence_wav(path, seconds, sr=16000):
    import soundfile as sf
    sf.write(str(path), np.zeros(int(seconds * sr), np.float32), sr)
    return path


def main():
    agent = build_agent()
    tmp = BASE / "runs_state"
    tmp.mkdir(exist_ok=True)
    issues = []

    def check(tag, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + tag + (" — " + str(detail) if detail else ""))
        if not cond:
            issues.append(tag)

    # R0: normal 5 s utterance -> establish carry, expect T=125
    w0 = silence_wav(tmp / "_b0.wav", 5.0)
    n, tails, _ = run(agent, "base", w0)
    check("base frames==125", n == 125, "got %d" % n)
    carry = tails

    # R1..R3: short final chunks, all stateful
    cases = [("t51", 2.04, 51), ("t55", 2.20, 55), ("t5", 0.20, 5)]
    for tag, secs, expect in cases:
        w = silence_wav(tmp / ("_b_%s.wav" % tag), secs)
        try:
            n, tails, _ = run(agent, tag, w, carry=carry)
        except Exception as e:
            check(tag + " no exception", False, "%r" % e)
            return 1
        check(tag + " frames==%d" % expect, n == expect, "got %d" % n)
        px, pw, sm = tails["prev_x"], tails["prev_wa"], tails["seam"]
        ok = px.shape[1] == 10 and pw.shape[1] == 10 and sm.shape[1] == 2
        check(tag + " tails exact [B,10]/[B,10]/[B,2]",
              ok, "%s %s %s" % (tuple(px.shape), tuple(pw.shape), tuple(sm.shape)))
        carry = tails

    # R4: normal request after the shorts — continuity must still work
    n, tails, _ = run(agent, "after", w0, carry=carry)
    check("after frames==125", n == 125, "got %d" % n)
    print("BOUNDARY-TEST " + ("OK" if not issues else "FAILED: %s" % issues))
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
