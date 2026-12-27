"""Headless Coordinator replay. Substitute text, microphone and DAC clock only.

Use a fresh output directory for each comparison. One synthesis per sentence
is shared across all render runs. Raw RGB and exact per-frame motion are saved
for offline comparison, independent of video encoder losses.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from app.config import settings
from app.main import Coordinator
from app.audio.audio import AudioSystem

CASES = {
    "neutral": ["Please put the blue paper back by the map."],
    "long": ["I walked down to the station this morning, picked up a paper, and sat on the bench by the clock. "
             "When I finally unfolded it, I found a lovely little note from you, and it made me smile."],
    "humour": ["I tried to write a joke about a broken pencil.", "There was no point. It still makes me laugh."],
    "concern": ["I am sorry you had such a difficult day. I am here with you."],
    "effort": ["I had to push hard to open that door."],
    "tension": ["For a moment I froze in fear, then I took a breath."],
    "handoff": ["Please bring the blue map."],
    "interruption": ["Maybe we could meet by the big blue bridge tomorrow morning."],
}

# A second script, separate from the motion development scenarios. No
# take numbers, timings or desired facial actions are passed to the avatar.
DIALOGUE = {
    "greeting": ["Oh, there you are! It's good to see you."],
    "curiosity": ["You made that yourself?"],
    "surprise": ["Really? That's incredible."],
    "punchline": ["I got up early to go for a run.", "I made it all the way to the coffee machine."],
    "support": ["I'm sorry. You don't have to figure it all out tonight."],
    "restraint": ["You're right. That wasn't funny. I'm listening."],
    "routine": ["Push the button on the side, then wait for the green light."],
    "diction": ["Maybe Paul could bring five small blue boxes by the front door."],
}


class Until:
    """Stop the ordinary listening worker once the requested job has finished."""
    def __init__(self, done):
        self.is_set = done

    def wait(self, seconds):
        raise RuntimeError("idle render stalled, see /tmp/her.log")


def replay(root, name, cache, engine=None, cases=None, *, scenarios=None):
    """Return the still-warm engine to the caller for matched runs. Close it after the last run."""
    out = root / name
    out.mkdir(exist_ok=True)
    anim = settings()["animation"]
    if cache is not None:
        anim["recorded_motion_cache"] = str(cache.resolve())
        anim["recorded_motion"] = True
    else:
        # Exercise the real launch settings, including the configured file.
        from app.animation.recorded_motion import DEFAULT_CACHE_REL
        cache = Path(DEFAULT_CACHE_REL)
        assert anim["cached_idle"] and anim["recorded_motion"]
    co = Coordinator(out)
    lib = co._recorded_motion
    if lib is None or lib.cache_path.resolve() != cache.resolve():
        raise RuntimeError("Expected cache failed to load")
    if hasattr(lib, "trace"):
        lib.trace = []
    co.vis = engine
    co.ensure_visual()
    if engine is not None:
        if hasattr(lib, "speech") and engine._ctc_head is None:
            engine.prepare_word_alignment()
    engine = co.vis
    print("Loaded", type(lib).__name__, lib.cache_path, "portrait", anim["portrait"],
          "speech", anim.get("recorded_motion_speech"), flush=True)
    bank = co._idle_bank
    co.audio = AudioSystem()
    co.audio._out_stream = SimpleNamespace(active=True, time=0.)
    co.state = "listening"
    clock = 0
    co._session_slot = lambda: clock
    metrics = {}
    render = co._render_visual
    renders = []
    current_offset = 0
    hub_frames = []

    def measured(*args, **kwargs):
        nonlocal current_offset
        speech = kwargs.get("motion_refiner")
        trace_from = len(lib.trace) if speech else 0
        torch.cuda.reset_peak_memory_stats()
        result = render(*args, **kwargs)
        frames, first, wall, track = result
        if speech:
            for event in lib.trace[trace_from:]:
                event["slot"] += current_offset
            current_offset += len(frames)
        if not hub_frames:
            hub_frames.append((frames, track))
        renders.append(dict(frames=len(frames), first_ms=first*1000, wall_ms=wall*1000,
                            peak_mb=torch.cuda.max_memory_allocated()/2**20,
                            device_used_mb=engine._poll_vram(), seed=kwargs.get("seed", 15)))
        return result

    co._render_visual = measured

    def synthesize(text, path):
        source = root / (hashlib.sha256(text.encode()).hexdigest() + ".wav")
        if not source.exists():
            wav, detail = co.audio.synthesize(text, source)
            if wav is None:
                raise RuntimeError(detail)
        shutil.copyfile(source, path)
        return path, "shared Kokoro"

    co.A = SimpleNamespace(synthesize=synthesize, Player=co.A.Player, TTS_SR=co.A.TTS_SR,
                           MAX_SPEECH_SECONDS=co.A.MAX_SPEECH_SECONDS,
                           expected_video_frames=co.A.expected_video_frames)

    def take():
        nonlocal clock
        frame, state, _ = co.current_frame()
        assert frame is not None
        co.mark_painted(co._candidate)
        clock += 1
        frames.append(frame)
        poses.append(co._painted_carry()["seam"][0, -1].numpy())
        active = bank._active
        events.append((state, active.name if active else None, co._candidate[2]))

    def save(key, audio=None, **extra):
        rgb = np.asarray(frames)
        np.save(out / f"{key}.npy", rgb)
        np.save(out / f"{key}.motion.npy", np.asarray(poses))
        if audio is None:
            audio = np.zeros(len(rgb)*960, np.float32)
        assert len(audio) == len(rgb)*960
        sf.write(out / f"{key}.wav", audio, 24000)
        metrics[key] = dict(n=len(rgb), events=events.copy(), renders=renders.copy(),
                            enabled_takes=sorted(int(i) for i in lib.enabled),
                            audio_sha256=hashlib.sha256(audio.tobytes()).hexdigest(), **extra)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        print(name, key, len(rgb), 'frames', flush=True)
        frames.clear()
        poses.clear()
        events.clear()
        renders.clear()

    frames, poses, events = [], [], []
    try:
        co.listen_loop(Until(lambda: bank.hub_carry is not None and
                             bank.next_missing_recorded_spec() is None and bool(bank.clips)))
        print(name, "bank", list(bank.clips), flush=True)
        for state, count in [("listening", 250), ("thinking", 450)]:
            co.state = state
            for _ in range(count):
                take()
            save(state)
        # Each speech trial starts at the same actual, painted neutral hub.
        for key, sentences in (scenarios or CASES).items():
            if cases and key not in cases:
                continue
            bank.reset_playback()
            co.state = "listening"
            co.emotion.reset()
            co._lookaway_exit_requested = False
            hub_rgb, hub_track = hub_frames[0]
            co.mark_painted((hub_rgb[-1], hub_track, len(hub_rgb)-1))
            if hasattr(lib, "trace"):
                lib.trace.clear()
            current_offset = 0
            if key == "handoff":
                for _ in range(24):
                    take()
            co.chat.generate = lambda _: sentences[0]
            start = time.perf_counter()
            if len(sentences) == 1:
                result = co.turn_text("Tell me more.")
                if "error" in result:
                    raise RuntimeError(result["error"])
            else:
                turn = co._begin_turn()
                turn.text = "Tell me a joke." if key in ("humour", "punchline") else "Tell me more."
                co._stream_reply(turn, sentences)
                assert len(turn.parts) == len(sentences)
            turn = co._turn
            if key == "handoff":
                assert turn.handoff_slot is not None
                while clock <= turn.handoff_slot:
                    take()
                assert co._painted[0] is turn.idle_bridge_frame
            pre = len(frames)
            co.start_playback(wait_for_paint=True)
            assert co.state == "speaking"
            pcm = (np.concatenate([part[1] for part in turn.parts]) if turn.parts
                   else sf.read(turn.wav, dtype="float32")[0])
            count = 38 if key == "interruption" else len(turn.frames)
            speech_renders = renders.copy()
            for i in range(count):
                turn.player.request.consumed = 960*i + 1
                take()
                assert frames[-1] is turn.frames[i]
            speech_end = time.perf_counter()
            if key == "interruption":
                co.cancel_turn()
                co.listen_loop(Until(lambda: bank.has_bridge and co._idle_cancel is None))
            else:
                co.listen_loop(Until(lambda: bank.has_bridge))
                turn.player.request.consumed = turn.player.request.total
                co.audio._output = None
                co.current_frame()
            for _ in range(55):
                take()
            audio = np.zeros(len(frames)*960, np.float32)
            audio[pre*960:pre*960+min(count*960, len(pcm))] = pcm[:count*960]
            save(key, audio, pre=pre, speech=count, sentences=sentences, speech_renders=speech_renders,
                 trial_ms=1000*(speech_end-start), trace=list(getattr(lib, "trace", [])))
        assert co.dropped == 0, co.dropped
        # Transfer ownership before tearing down this scenario's coordinator.
        # The next trial must keep the same CUDA worker and cached portrait.
        co.vis = None
    finally:
        co.audio._out_stream = None
        co.shutdown()
    return engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument("cache", type=Path, nargs="?", help="Leave out to use the normal launcher settings")
    parser.add_argument("--speech-off", action="store_true", help="Control with FLOAT speech alone")
    parser.add_argument("--dialogue", action="store_true", help="Evaluate a second conversation script")
    args = parser.parse_args()
    if args.speech_off:
        settings()["animation"]["recorded_motion_speech"] = False
    os.environ["KATE_LAUNCH_BACKEND"] = "echo"
    args.root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(15)
    replay(args.root, args.name, args.cache, scenarios=DIALOGUE if args.dialogue else CASES).close()


if __name__ == "__main__":
    main()
