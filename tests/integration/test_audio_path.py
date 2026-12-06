#!/usr/bin/env python3
"""test_audio_path.py — stream-based audio verification (no sd.rec/sd.play).

1. synthesize Kokoro bf_lily -> verify_wav ok + non-silent stats
2. open persistent output stream -> play tone -> assert callback-counted
   frames advance (real presentation timing, not process exit code)
3. open persistent input stream -> record 1 s -> assert frames captured
4. error paths: empty text -> (None, reason); invalid wav rejected
Skips stream checks with a stated reason if no audio device exists.
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))


def main():
    from app.audio.audio import AudioSystem, verify_wav
    import numpy as np
    au = AudioSystem()
    ins, outs = au.devices()
    print("inputs: %d outputs: %d" % (len(ins), len(outs)))
    if not outs:
        print("SKIP output: no output device")
    # 1. synthesize + verify
    wav = Path("/tmp/test_path.wav")
    out, info = au.synthesize("Hello there, this is a stream test.", wav)
    assert out is not None, "tts failed: %s" % info
    ok, detail, stats = verify_wav(out)
    assert ok, "synth failed verification: %s %s" % (detail, stats)
    assert stats["peak"] > 0.02 and stats["seconds"] > 0.5, stats
    print("PASS synth verified:", stats)
    # 4. invalid input rejected
    bad = Path("/tmp/test_bad.wav")
    bad.write_bytes(b"not a wav")
    ok, detail, _ = verify_wav(bad)
    assert not ok, "bad wav accepted!"
    print("PASS invalid wav rejected:", detail)
    out2, info2 = au.synthesize("   ", Path("/tmp/test_empty.wav"))
    assert out2 is None and "empty" in info2, info2
    print("PASS empty text refused:", info2)
    if not outs:
        print("DONE (no output device; synthesis verified)")
        return 0
    # 2. output stream + callback-counted playback
    ok, msg = au.open_output()
    assert ok, msg
    print("PASS", msg)
    n0 = au.frames_played
    sr = au.out_sr
    t = np.arange(int(sr * 0.5)) / sr
    au.play_array((0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr)
    t0 = time.perf_counter()
    while au.frames_played - n0 < int(sr * 0.4) and time.perf_counter() - t0 < 5:
        time.sleep(0.05)
    got = au.frames_played - n0
    assert got >= int(sr * 0.4), "only %d frames played" % got
    print("PASS stream playback: %d callback-counted frames" % got)
    # 3. input stream
    if ins:
        ok, msg = au.open_input()
        assert ok, msg
        print("PASS", msg)
        time.sleep(0.3)
        n1 = au.frames_captured
        time.sleep(1.0)
        assert au.frames_captured > n1, "no frames captured"
        lvl = au.input_level()
        print("PASS input captured %d frames, level=%.4f" % (au.frames_captured - n1, lvl))
        au.close_input()
    else:
        print("SKIP input: no input device")
    au.close_output()
    print("AUDIO-PATH ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
