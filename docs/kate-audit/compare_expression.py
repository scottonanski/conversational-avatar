"""Render identical audio under three existing conditioning modes for paired review."""
import json
import math
import threading
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import soundfile as sf
import torch

from app.animation.visual import VisualEngine
from app.audio.audio import AudioSystem
from tests.integration.float_window_probe import save_review

OUT = Path(__file__).resolve().parent
TEXT = "I thought we'd lost the blue box, but here it is, safe and sound."


def main():
    wav = OUT / "blue-box.wav"
    if not wav.exists():
        audio = AudioSystem()
        try:
            path, detail = audio.synthesize(TEXT, wav)
            assert path, detail
        finally:
            audio.close_synthesis()
    info = sf.info(wav)
    count = math.ceil(info.frames * 25 / info.samplerate)
    torch.manual_seed(103)
    engine = VisualEngine()
    encoder = engine.model.emotion_encoder
    predictions = []
    predict = encoder.predict_emotion

    def observe(*args, **kwargs):
        result = predict(*args, **kwargs)
        predictions.append(result.detach().cpu().tolist())
        return result

    rows = []
    timings = {}
    with patch.object(encoder, "predict_emotion", observe):
        for mode in ("S2E", "sad", "happy"):
            frames, first, wall, _ = engine.render_frames(
                wav, limit=count, cancel=threading.Event(), emo=mode, seed=15)
            rows.append([cv2.resize(f, (320, 320), interpolation=cv2.INTER_AREA) for f in frames])
            timings[mode] = {"first_batch_s": first, "complete_s": wall}
            del frames
    combined = [np.hstack(frame_set) for frame_set in zip(*rows)]
    save_review(OUT, "expression-comparison", combined, wav)
    strip = np.vstack([np.hstack([row[i] for i in (count // 4, count // 2, count * 3 // 4)])
                       for row in rows])
    cv2.imwrite(str(OUT / "expression-samples.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    print(json.dumps({"frames": count, "seconds": info.duration, "predictions": predictions,
                      "labels": encoder.id2label, "timings": timings}))


if __name__ == "__main__":
    main()
