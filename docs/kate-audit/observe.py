"""Time existing native conversation probe callbacks without changing the application."""
import json
import logging
import os
import time
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from app import main as app
from tests.integration import test_native_conversation as probe

turns = defaultdict(dict)
frames = defaultdict(list)
measure_lips = os.getenv("KATE_AUDIT_LIPS") == "1"
original_paint = app.Coordinator.mark_painted


def paint(co, candidate):
    original_paint(co, candidate)
    turn = co._turn
    if co.state != "speaking" or candidate is None or turn is None:
        return
    if not any(candidate[1] is part[3] for part in turn.parts):
        return
    row = turns[turn.id]
    times = row.setdefault("paints", [])
    if not times or times[-1][0] != co._last_idx:
        times.append((co._last_idx, time.perf_counter() - turn.start))
        if measure_lips and co._last_idx < 25:
            frames[turn.id].append(candidate[0])
    anchor = turn.player.dac_start_monotonic
    if anchor is not None and "signal_s" not in row:
        above = np.flatnonzero(np.abs(turn.parts[0][1]) > 0.01)
        row["dac_s"] = anchor - turn.start
        if len(above):
            row["signal_s"] = row["dac_s"] + above[0] / co.audio.out_sr


if __name__ == "__main__":
    app.LOG.addHandler(logging.StreamHandler())
    with patch.object(app.Coordinator, "mark_painted", paint):
        try:
            probe.main()
        finally:
            if measure_lips and frames:
                import face_alignment
                import torch
                torch.hub.set_dir(str(app.BASE / "models/face-alignment"))
                detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                                       flip_input=False)
                for turn_id, sequence in frames.items():
                    aperture = []
                    for image in sequence:
                        points = detector.get_landmarks_from_image(image)[0]
                        aperture.append(np.linalg.norm(points[62] - points[66]) /
                                        np.linalg.norm(points[48] - points[54]))
                    turns[turn_id]["lip_aperture"] = list(map(float, aperture))
                    for i in range(1, len(aperture) - 1):
                        if min(aperture[i:i + 2]) > aperture[0] + 0.05:
                            turns[turn_id]["mouth_open_paint_s"] = turns[turn_id]["paints"][i][1]
                            break
            for turn_id, row in turns.items():
                slots = row.pop("paints")
                gaps = np.diff([t for _, t in slots])
                if len(gaps):
                    row.update(first_paint_s=slots[0][1], slots=len(slots),
                               paint_fps=1 / gaps.mean(),
                               p95_gap_ms=np.percentile(gaps, 95) * 1000,
                               max_gap_ms=gaps.max() * 1000)
                print("OBSERVED", turn_id, json.dumps(row), flush=True)
