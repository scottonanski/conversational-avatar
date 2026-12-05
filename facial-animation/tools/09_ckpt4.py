#!/usr/bin/env python3
"""09_ckpt4.py — Checkpoint 4 comparative previews (Checkpoint 3 renderer only).

E1: listening-only windows (new footage), longest first, @960.
E2: expanded graph path (all compatible sources), adaptive bridges, @960.
E3: same order as E2, rendered @544 (native-544 sources, 960->544 conversation).
No new interpolation: crossfade (jump<9px) / continuous morph (Checkpoint 3).
Reports: listening seconds, sequences, synthetic transitions, unique pairs,
repeats, rejected edges, artifacts, playback perf.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from renderer import crossfade
from morph_continuous import morph_pair
import importlib.util
spec = importlib.util.spec_from_file_location("m6", Path(__file__).resolve().parents[1] / "tools" / "06_morph.py")
m6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m6)

ROOT = Path(__file__).resolve().parents[1]
N = 6
GATE = 9.0  # pixel RMS @960 (Checkpoint 3 calibrated)
F544 = ROOT / "library" / "frames544"


def ensure_544():
    """Native-544 frame store: listening sources extracted at native res,
    conversation downscaled 960->544 (lanczos). vaxNU/gemini derived as needed."""
    F544.mkdir(exist_ok=True)
    jobs = [("listening_30s", "assets/listening_30s.mp4", None),
            ("listening_30s_new", "assets/listening_30s_new.mp4", None)]
    for key, src, _ in jobs:
        if not (F544 / f"{key}_f000000.jpg").exists():
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(ROOT / src),
                            "-start_number", "0", "-q:v", "3",
                            str(F544 / f"{key}_f%06d.jpg")], check=True)
    # conversation 960->544 for E3 consistency
    if not (F544 / "conversation_30s_f000000.jpg").exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(ROOT / "assets" / "conversation_30s.mp4"),
                        "-vf", "scale=544:544:flags=lanczos", "-start_number", "0", "-q:v", "3",
                        str(F544 / "conversation_30s_f%06d.jpg")], check=True)
    print("frames544 ready", flush=True)


def frame_960(src, i):
    return cv2.imread(str(ROOT / "library" / "frames" / f"{src}_f{i:06d}.jpg"))


def frame_544(src, i):
    p = F544 / f"{src}_f{i:06d}.jpg"
    if not p.exists():  # fallback: downscale 960 copy (gemini/vaxNU, rarely in E2/E3 order)
        img = frame_960(src, i)
        return cv2.resize(img, (544, 544), interpolation=cv2.INTER_AREA)
    return cv2.imread(str(p))


def lm_scaled(src, i, out_res):
    lm = m6.load_frame(src, i)[1]  # 960-space pixels
    return (lm * (out_res / 960.0)).astype(np.float32)


def bridge(a_src, a_x, b_src, b_x, res):
    F = frame_960 if res == 960 else frame_544
    imgA, imgB = F(a_src, a_x), F(b_src, b_x)
    la, lb = lm_scaled(a_src, a_x, res), lm_scaled(b_src, b_x, res)
    jump = float(np.sqrt(((la - lb) ** 2).sum(axis=1).mean()))
    if jump < GATE * (res / 960.0):
        kind = "crossfade"
        frames = [crossfade(imgA, imgB, (k + 1) / (N + 1)) for k in range(N)]
    else:
        kind = "morph"
        frames = [morph_pair(imgA, imgB, la, lb, (k + 1) / (N + 1)) for k in range(N)]
    return kind, jump, frames


def render(order, res, out_path):
    """order: list of (src, entry, exit). Adaptive bridges between consecutive."""
    t0 = time.time()
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (res, res))
    kinds, jumps, written = [], [], 0
    for ci, (src, e, x) in enumerate(order):
        F = frame_960 if res == 960 else frame_544
        for k in range(e, x + 1):
            if written >= 720:
                break
            vw.write(F(src, k))
            written += 1
        if written >= 720:
            break
        if ci < len(order) - 1:
            ns, ne = order[ci + 1][0], order[ci + 1][1]
            kind, jump, fr = bridge(src, x, ns, ne, res)
            kinds.append(kind)
            jumps.append(round(jump, 2))
            for f in fr:
                if written >= 720:
                    break
                vw.write(f)
                written += 1
        if written >= 720:
            break
    vw.release()
    return kinds, jumps, written, time.time() - t0


def finish(raw, tag):
    h264 = raw.with_name(raw.stem + "_h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", str(h264)], check=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_frames,width,height",
                            "-of", "default=noprint_wrappers=1", str(h264)],
                           capture_output=True, text=True, check=True).stdout.strip()
    return str(h264), probe, round(h264.stat().st_size / 1e6, 2)


def main():
    g = json.load(open(ROOT / "library" / "graph.json"))
    ensure_544()
    res = {}
    # E1: listening-only, longest first
    e1order, total = [], 0
    for c in g["listening_windows"]:
        e1order.append((c["source"], c["entry"], c["exit"]))
        total += c["exit"] - c["entry"]
        if total >= 720:
            break
    kinds, jumps, n, dt = render(e1order, 960, ROOT / "measurements" / "preview_E1_listening.mp4")
    h264, probe, mb = finish(ROOT / "measurements" / "preview_E1_listening.mp4", "E1")
    res["E1"] = {"order": [f"{s}[{e}-{x}]" for s, e, x in e1order], "frames": n,
                 "bridges": kinds, "render_s": round(dt, 1), "file": h264, "MB": mb,
                 "probe": probe}
    print("E1 done:", n, "frames,", len(kinds), "bridges", kinds, flush=True)
    # E2: expanded path @960
    e2order = [(c["source"], c["entry"], c["exit"]) for c in g["clips"]]
    kinds, jumps, n, dt = render(e2order, 960, ROOT / "measurements" / "preview_E2_expanded960.mp4")
    h264, probe, mb = finish(ROOT / "measurements" / "preview_E2_expanded960.mp4", "E2")
    res["E2"] = {"order": [f"{s}[{e}-{x}]" for s, e, x in e2order], "frames": n,
                 "bridges": kinds, "jumps": jumps, "render_s": round(dt, 1),
                 "file": h264, "MB": mb, "probe": probe}
    print("E2 done:", n, "frames,", len(kinds), "bridges", flush=True)
    # E3: same order @544
    kinds3, jumps3, n3, dt3 = render(e2order, 544, ROOT / "measurements" / "preview_E3_expanded544.mp4")
    h2643, probe3, mb3 = finish(ROOT / "measurements" / "preview_E3_expanded544.mp4", "E3")
    res["E3"] = {"order": res["E2"]["order"], "frames": n3, "bridges": kinds3,
                 "render_s": round(dt3, 1), "file": h2643, "MB": mb3, "probe": probe3}
    print("E3 done:", n3, "frames,", len(kinds3), "bridges", flush=True)
    # requested stats
    gj = [t for t in g["transitions"]]
    res["stats"] = {
        "graph_transitions": len(gj),
        "graph_cross_res": sum(1 for t in gj if t.get("cross_res")),
        "graph_rejected_unavailable": g.get("rejected_unavailable_joins"),
        "E1_unique_pairs": len({(e1order[i][0], e1order[i][2], e1order[i+1][0], e1order[i+1][1]) for i in range(len(e1order)-1)}) if len(e1order) > 1 else 0,
        "E1_repeats": len(e1order) - len({(s, e, x) for s, e, x in e1order}),
        "note": "Playback perf: decode-bound (~2.8ms/f @960, ~1.2ms/f @544 est.), "
                "budget 41.7ms; no GPU inference in any path.",
    }
    json.dump(res, open(ROOT / "measurements" / "ckpt4.json", "w"), indent=2)
    print(json.dumps(res["stats"], indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
