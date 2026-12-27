"""Replay both sides of a conversation with no live devices or external services.

The incoming voice and camera cues are fixtures. The voice activity detector,
motion selection, renderer, carry at the handoff and clocked playback are live.
Use the separate offscreen playback check to test wall-clock deadlines.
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
from scipy.signal import resample_poly
import soundfile as sf

from app.animation.listening import VoiceProsody
from app.audio.audio import AudioSystem
from app.audio.voice import VoiceActivity
from app.main import Coordinator
from scripts.render_motion_review import Until
from scripts.verify_motion_review import single, verify


# Only the simulated interlocutor sees these cues. No facial instruction or
# event marker is supplied to Kate's speech generator.
CONVERSATION = [
    ("idea", "I've been working on something, and I think it's finally ready to show you.",
     "Oh, let's see it. What did you make?", None, 0.),
    ("success", "My daughter rode her bike all the way down the block today, all by herself.",
     "That's wonderful! Did you manage to catch it on video?", "smiling", 1.15),
    ("question", "Do you remember that little wooden boat we saw down by the river?",
     "The one with the blue stripe?", "surprised", 1.35),
    ("worry", "The test results were supposed to come back today. I still haven't heard anything.",
     "I'm sorry. Waiting like that can be exhausting.", "concerned", 1.2),
    ("story", "We ended up walking the whole way home, in the rain, and laughing about it.",
     "I bet you were absolutely soaked.", None, 0.),
]


def voices(root):
    system = AudioSystem()
    try:
        for key, prompt, reply, _, _ in CONVERSATION:
            for text, voice, language, role in ((prompt, "am_michael", "en-us", "guest"),
                                                (reply, None, None, "kate")):
                path = root/f"{key}-{role}.wav"
                if not path.exists():
                    ok, detail = system.synthesize(text, path, voice, language)
                    if not ok:
                        raise RuntimeError(detail)
                print(path.name, round(sf.info(path).duration, 2), flush=True)
    finally:
        system.close()


def render(root, name, engine=None, *, control=False):
    folder = root/name
    folder.mkdir(exist_ok=True)
    co = Coordinator(folder, hands_free=False)
    co.vis = engine
    co.ensure_visual()
    co.audio = AudioSystem()
    co.audio._out_stream = SimpleNamespace(active=True, time=0.)
    if control:
        co._listener = None
    bank = co._idle_bank
    clock = 0
    co._session_slot = lambda: clock
    co.state = "listening"
    co.vision = SimpleNamespace(cue=lambda: cue, stop=lambda: None)
    meta = {}
    detector, prosody = VoiceActivity(), VoiceProsody()
    frames, responses = [], []
    last_event = None
    cue = None

    def paint():
        nonlocal clock
        frame, *_ = co.current_frame()
        assert frame is not None
        co.mark_painted(co._candidate)
        frames.append(frame)
        clock += 1

    def synthesize(text, path):
        assert text == reply
        shutil.copyfile(root/f"{key}-kate.wav", path)
        return path, "shared Kokoro"

    co.A = SimpleNamespace(synthesize=synthesize, Player=co.A.Player, TTS_SR=co.A.TTS_SR,
                           MAX_SPEECH_SECONDS=co.A.MAX_SPEECH_SECONDS,
                           expected_video_frames=co.A.expected_video_frames)
    try:
        co.listen_loop(Until(lambda: bank.hub_carry is not None and
                             bank.next_missing_recorded_spec() is None and bool(bank.clips)))
        for key, prompt, reply, camera, camera_at in CONVERSATION:
            cue = None
            frames.clear()
            responses.clear()
            speaker, sr = sf.read(root/f"{key}-guest.wav", dtype="float32")
            assert sr == 24000
            speaker = np.pad(speaker, (0, -len(speaker) % 960 + 12*960))
            captured = resample_poly(speaker, 2, 3).astype(np.float32)
            detector.reset()
            prosody.reset()
            start = clock
            pcm_slots = []
            for j in range(len(speaker)//960):
                chunk = captured[j*640:(j+1)*640]
                detector.feed(chunk)
                co.voice_provisional = detector.provisional
                pcm_slots.append(int(co.voice_provisional))
                cue = camera if camera_at <= j/25 < camera_at+1.25 else None
                beat = prosody.feed(chunk, detector.provisional)
                if co._listener and beat:
                    co._listener.voice(clock, beat)
                paint()
                if co._listener and co._listener.pending:
                    # Let the actual worker handle a single requested edit.
                    # Do not advance the presentation clock while benchmarking
                    # a non-real-time render. The live test uses wall time.
                    if bank.can_respond(clock, co._listener):
                        since = time.perf_counter()
                        co.listen_loop(Until(lambda: co._listener.pending is None and co._idle_cancel is None))
                        if bank.last_response is not last_event and bank.last_response:
                            last_event = bank.last_response
                            slot, event = last_event
                            responses.append(dict(kind=event.kind, source=event.source, request=event.slot-start,
                                                  at=slot-start, length=event.length,
                                                  render_ms=round(1000*(time.perf_counter()-since), 1)))
            co.voice_provisional = False
            # The interlocutor is finished. The no-provider reply uses the
            # normal first-chunk reconciliation and actual handoff pose.
            co.vision = None
            co.chat.generate = lambda _: reply
            result = co.turn_text(prompt)
            if "error" in result:
                raise RuntimeError(result)
            turn = co._turn
            while turn.handoff_slot is not None and clock <= turn.handoff_slot:
                paint()
            co.start_playback(wait_for_paint=True)
            assert co.state == "speaking"
            kate, rate = sf.read(turn.wav, dtype="float32")
            assert rate == sr
            spoken_at = len(frames)
            for i in range(len(turn.frames)):
                turn.player.request.consumed = i*960+1
                paint()
                assert frames[-1] is turn.frames[i]
            co.listen_loop(Until(lambda: bank.has_bridge))
            turn.player.request.consumed = turn.player.request.total
            co.audio._output = None
            co.current_frame()
            co.vision = SimpleNamespace(cue=lambda: cue, stop=lambda: None)
            cue = None
            for _ in range(55):
                paint()
            pcm = np.zeros(len(frames)*960, np.float32)
            pcm[:len(speaker)] = speaker
            pcm[spoken_at*960:spoken_at*960+len(kate)] = kate
            meta[key] = dict(n=len(frames), pre=0, speech=len(frames), kate_at=spoken_at,
                             kate_frames=len(turn.frames), listening=len(speaker)//960,
                             camera=camera, camera_at=camera_at, hearing=pcm_slots, responses=responses.copy(),
                             audio_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
            np.save(folder/f"{key}.npy", np.asarray(frames))
            sf.write(folder/f"{key}.wav", pcm, sr)
            (folder/"metrics.json").write_text(json.dumps(meta, indent=1))
            print(name, key, len(frames), responses, flush=True)
        assert co.dropped == 0
        engine = co.vis
        co.vis = None  # The caller reuses the worker for the matched control.
    finally:
        co.audio._out_stream = None
        co.shutdown()
    return engine


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--voices", action="store_true", help="Only prepare shared voices")
    p.add_argument("--control", action="store_true", help="Also render without the listener")
    p.add_argument("--encode", action="store_true", help="Encode and verify existing frames")
    args = p.parse_args()
    os.environ["KATE_LAUNCH_BACKEND"] = "echo"
    args.root.mkdir(parents=True, exist_ok=True)
    if args.encode:
        keys = [row[0] for row in CONVERSATION]
        movie = args.root/"KATE-listening.mp4"
        single(args.root, "live", keys, movie)
        verify(args.root, movie, ["live"], keys)
    else:
        voices(args.root)
        if not args.voices:
            engine = render(args.root, "live")
            try:
                if args.control:
                    render(args.root, "quiet", engine, control=True)
            finally:
                engine.close()
