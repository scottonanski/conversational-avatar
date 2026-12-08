import json, math, threading, time
from pathlib import Path
import cv2, numpy as np, soundfile as sf, torch
from app.animation.visual import VisualEngine
from tests.integration.float_window_probe import save_review
out = Path('docs/kate-audit')
wav = out / 'blue-box.wav'
info = sf.info(wav)
count = math.ceil(info.frames * 25 / info.samplerate)
torch.manual_seed(103)
engine = VisualEngine()
sample = engine.model.sample
rows, timings = [], {}
for label, scale in [('sad', 1.0), ('sad', 3.0), ('happy', 3.0)]:
    def guided(*args, **kwargs):
        kwargs['e_cfg_scale'] = scale
        return sample(*args, **kwargs)
    engine.model.sample = guided
    start = time.perf_counter()
    frames, first, wall, _ = engine.render_frames(wav, limit=count, cancel=threading.Event(), emo=label, seed=15)
    timings[f'{label}_{scale}'] = {'wall_s': wall, 'first_s': first, 'elapsed_s': time.perf_counter()-start}
    rows.append([cv2.resize(f, (320, 320), interpolation=cv2.INTER_AREA) for f in frames])
    del frames
save_review(out, 'expression-guidance', [np.hstack(x) for x in zip(*rows)], wav)
strip = np.vstack([np.hstack([row[i] for i in (count//4, count//2, count*3//4)]) for row in rows])
cv2.imwrite(str(out / 'expression-guidance.jpg'), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
print(json.dumps(timings))
