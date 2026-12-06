#!/usr/bin/env python3
"""test_audio_order.py — the requeue defect, proven through the production path.

Feeds uniquely identifiable sequential PCM through AudioSystem._drain —
the exact routine the output-stream callback calls — with varying block
sizes. Asserts exact sample order, exact count, continuity. Counting
alone cannot catch reordering, so every sample is compared.

Defect (fixed): a partially consumed chunk was put at the TAIL of the
output queue, letting later chunks play before earlier samples.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))


def main():
    import numpy as np
    from app.audio import audio as A
    au = A.AudioSystem(out_sr=16000)  # match test sr: no resampling, exact samples
    total = 30000
    src = (np.arange(total, dtype=np.float32) + 1.0) / total  # unique, ordered
    au.play_array(src, 16000)
    blocks = [512, 3000, 511, 4096, 100, 2048, 7000, 333, 5000]
    got_parts = []
    bi = 0
    while sum(map(len, got_parts)) < total:
        b = blocks[bi % len(blocks)]
        bi += 1
        data, n = au._drain(b)
        assert n <= b and len(data) == b, (b, n)
        got_parts.append(data[:n])
    got = np.concatenate(got_parts)
    want = src
    n = min(len(got), total)
    if len(got) != total or not np.array_equal(got, want):
        bad = [(i, float(got[i]), float(want[i]))
               for i in range(n) if got[i] != want[i]][:5]
        print("FAIL order: got %d/%d samples, first diffs %s" % (len(got), total, bad))
        return 1
    d = np.diff(got)
    step = 1.0 / total
    assert bool((abs(d - step) < 1e-6).all()), "FAIL continuity"  # float32 rounding
    print("PASS order: %d samples exact, continuous, blocks=%s" % (total, blocks))
    print("underruns: %d" % au.underruns)
    return 0


if __name__ == "__main__":
    sys.exit(main())
