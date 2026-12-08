"""Measure first-segment preparation for identical text with two boundaries."""
import json
import threading
import time
from pathlib import Path

from app.animation.visual import VisualEngine
from app.audio.audio import AudioSystem, expected_video_frames

OUT = Path('docs/kate-audit')
TEXT = {
    'clause': 'The rain slowly soaks into the soil,',
    'sentence': 'The rain slowly soaks into the soil, helping the flowers and trees grow strong.',
}


def main():
    visual = VisualEngine()
    audio = AudioSystem()
    rows = []
    try:
        for iteration in range(4):
            for name in (('sentence', 'clause') if iteration % 2 == 0 else ('clause', 'sentence')):
                start = time.perf_counter()
                path, detail = audio.synthesize(TEXT[name], OUT / f'phrase-{name}.wav')
                assert path, detail
                synthesized = time.perf_counter() - start
                frames, first, wall, _ = visual.render_frames(
                    path, limit=expected_video_frames(path), cancel=threading.Event())
                rows.append(dict(iteration=iteration, text=name, tts_s=synthesized,
                                 float_s=wall, first_batch_s=first, frames=len(frames)))
        print(json.dumps(rows))
    finally:
        audio.close_synthesis()


if __name__ == '__main__':
    main()
