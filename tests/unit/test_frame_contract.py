#!/usr/bin/env python3
"""test_frame_contract.py — coordinator must expect exactly what the
renderer emits. No GPU needed: pure arithmetic over real wav headers.

The renderer computes T = ceil(samples * fps / sr). The coordinator must
use the same formula. The old code used int(round(duration * 25)) + 1,
which overshoots on exact-second audio (4.0 s -> 101 expected vs 100
rendered) and made every turn wait out a quiet timeout for a frame
that would never exist.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))


def renderer_frames(n_samples, fps=25, sr=16000):
    return math.ceil(n_samples * fps / sr)


def old_coordinator_formula(duration):
    return int(round(duration * 25)) + 1


CASES = [
    # (seconds, sr) pairs: exact durations plus fractional ones
    (1.0, 16000), (2.0, 16000), (4.0, 16000), (5.0, 16000),
    (2.04, 16000), (2.2, 16000), (0.2, 16000), (3.7, 16000),
    (125.0 / 25, 16000), (4.625, 16000),
]


def main():
    import tempfile
    import numpy as np
    import soundfile as sf
    from app.audio import audio as A

    mismatches = []
    for secs, sr in CASES:
        p = Path(tempfile.gettempdir()) / ("contract_%d.wav" % int(secs * 1000))
        sf.write(str(p), np.zeros(int(secs * sr), np.float32), sr)
        info = sf.info(str(p))
        rend = renderer_frames(info.frames)
        old = old_coordinator_formula(info.duration)
        if old != rend:
            mismatches.append((secs, old, rend))
    if mismatches:
        print("OLD formula disagrees with renderer (this is the bug):")
        for secs, old, rend in mismatches:
            print("  %.3fs: coordinator expected %d, renderer emits %d" % (secs, old, rend))
    else:
        print("note: old formula happens to agree on all sampled durations")

    n_fail = 0
    for secs, sr in CASES:
        p = Path(tempfile.gettempdir()) / ("contract_%d.wav" % int(secs * 1000))
        info = sf.info(str(p))
        rend = renderer_frames(info.frames)
        got = A.expected_video_frames(p)
        ok = got == rend
        print(("PASS" if ok else "FAIL") + " contract %.3fs: helper=%d renderer=%d"
              % (secs, got, rend))
        n_fail += not ok
    # exact-second durations must not overshoot (the reported 4.0s -> 101 case)
    p = Path(tempfile.gettempdir()) / "contract_4000.wav"
    sf.write(str(p), np.zeros(4 * 16000, np.float32), 16000)
    if A.expected_video_frames(p) != 100:
        print("FAIL exact 4.0 s must be exactly 100 frames")
        n_fail += 1
    else:
        print("PASS exact 4.0 s -> 100 frames")
    print("CONTRACT-TEST " + ("OK" if n_fail == 0 else "FAILED"))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
