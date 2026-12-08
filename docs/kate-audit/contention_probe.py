"""Compare warm Kokoro and FLOAT work alone and concurrently with identical inputs."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


from app.animation.visual import VisualEngine
from app.audio.audio import AudioSystem, expected_video_frames
from compare_expression import OUT, TEXT


def main():
    avatar = VisualEngine()
    speech = AudioSystem()
    wav = OUT / "blue-box.wav"
    limit = expected_video_frames(wav)
    rows = []
    with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=2) as pool:
        def synth():
            start = time.perf_counter()
            path, detail = speech.synthesize(TEXT, Path(folder) / "speech.wav")
            assert path, detail
            return time.perf_counter() - start

        def render():
            frames, first, wall, _ = avatar.render_frames(wav, limit=limit, cancel=threading.Event())
            assert len(frames) == limit
            return wall

        try:
            synth()
            render()
            for order in (("alone", "overlap"), ("overlap", "alone"), ("alone", "overlap")):
                for mode in order:
                    if mode == "alone":
                        tts, visual = synth(), render()
                    else:
                        task = pool.submit(synth)
                        visual = render()
                        tts = task.result()
                    rows.append({"mode": mode, "tts_s": tts, "float_s": visual})
        finally:
            speech.close_synthesis()
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
