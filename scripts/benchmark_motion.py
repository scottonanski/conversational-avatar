"""Time the installed speech renderer on shared WAVs, separate from TTS and playback."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch

from app.config import settings
from app.main import Coordinator
from scripts.render_motion_review import CASES


def benchmark(root, repeats):
    os.environ["KATE_LAUNCH_BACKEND"] = "echo"
    cfg = settings()["animation"]
    co = Coordinator(root, hands_free=False)
    rows = []

    def render(scene):
        text = CASES[scene][0]
        wav = root / (hashlib.sha256(text.encode()).hexdigest() + ".wav")
        count = co.A.expected_video_frames(wav)
        co.emotion.reset()
        plan = co.emotion.plan_speech(text, user_text="Tell me more.", mode=cfg["emotion_mode"],
                                      base_e_cfg=cfg["e_cfg_scale"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        frames, first, _, track = co._render_visual(
            wav, limit=count, cancel=threading.Event(), emo=plan.as_float_input(),
            prev_emo=plan.prev_as_tensor(), e_cfg_scale=plan.e_cfg_scale,
            carry=None, track_motion=True, **co._speech_motion(count, text, None, plan.intent))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        assert len(frames) == count and track.at(count-1)["seam"].isfinite().all()
        return dict(scene=scene, frames=count, first_ms=first*1000, seconds=seconds,
                    fps=count/seconds, allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    device_used_mib=co.vis._poll_vram())

    try:
        if not co._recorded_motion or not cfg["recorded_motion_speech"]:
            raise RuntimeError("Expected the installed KATE motion model")
        co.ensure_visual()
        print(torch.cuda.get_device_name(), co._recorded_motion.cache_path)
        render("neutral")
        render("long")
        cases = ["neutral", "long", "humour", "concern", "effort", "tension"]
        for _ in range(repeats):
            rows.extend(render(scene) for scene in cases)
            cases = cases[1:] + cases[:1]
        with (root/"timing.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(len(rows), "renders,", sum(r["frames"] for r in rows), "frames,",
              round(sum(r["frames"] for r in rows)/sum(r["seconds"] for r in rows), 2), "fps")
        for key in ("first_ms", "fps", "allocated_mib", "device_used_mib"):
            print(key, "min / median / p95 / max", np.round(
                np.percentile([r[key] for r in rows], [0, 50, 95, 100]), 2))
    finally:
        co.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    benchmark(args.root, args.repeats)
