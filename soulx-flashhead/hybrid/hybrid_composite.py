#!/usr/bin/env python3
"""hybrid_composite.py — 512-neural motion + photographic detail -> 800x800.

Reads ONLY existing artifacts. Writes ONLY new files under hybrid/.
No new dependencies (cv2, numpy, scipy, mediapipe, ffmpeg).

Paths:
  P1 quality  : full Delaunay mesh warp of portrait to neural geometry
                (offline cost OK for the demo render).
  P2 realtime : global-affine warp + feathered neural mouth/eyes composite
                (timed against the 11.25 ms/frame sequential budget).

VAD gate with hangover: hybrid runs continuously over voiced spans; no
renderer switching on momentary pauses. Photographic idle takes over only
after sustained silence (hangover, default 1.0 s).

Usage:
  hybrid_composite.py --selftest   # fast synthetic checks, no models
  hybrid_composite.py --demo       # full C demo + metrics + compare strip
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FDIR = Path("/home/scott/Development/facial-animation-research/facial-animation")
sys.path.insert(0, str(FDIR / "app"))
TASK = FDIR / "models" / "face_landmarker.task"
NEURAL512 = BASE / "outputs" / "flash512_speech.mp4"
REF768 = BASE / "outputs" / "flash768_speech.mp4"
PORTRAIT = BASE / "assets_portrait.png"
AUDIO = BASE / "outputs" / "speech_5s.wav"
OUT = HERE / "hybrid800_demo.mp4"
METRICS = HERE / "metrics.json"
STRIP = HERE / "compare_ABC.png"
STABLE = [33, 263, 168, 6, 197]
FPS = 25


# ---------- landmarks ----------

def make_landmarker(video=False):
    import mediapipe as mp
    M = mp.tasks.vision
    opts = M.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(TASK)),
        running_mode=M.RunningMode.VIDEO if video else M.RunningMode.IMAGE,
        num_faces=1, min_face_detection_confidence=0.3)
    return M.FaceLandmarker.create_from_options(opts)


def detect(det, bgr, t_ms=None, video=False):
    import mediapipe as mp
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = det.detect_for_video(img, t_ms) if video else det.detect(img)
    if not res.face_landmarks:
        return None
    h, w = bgr.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])


def face_metrics(lm):
    """Anchor geometry from verified indices only: 13/14 lips (repo PLAN +
    03_segments.py), 61/291 mouth corners (canonical FaceMesh), 33/263 eye
    outers (repo STABLE), 468-472/473-477 irides (FaceLandmarker documented)."""
    assert lm.shape[0] >= 478, lm.shape
    mouth_c = (lm[13] + lm[14]) / 2.0
    mouth_w = float(np.linalg.norm(lm[291] - lm[61]))
    mouth_h = float(np.linalg.norm(lm[14] - lm[13]))
    irisL = lm[468:473].mean(0)
    irisR = lm[473:478].mean(0)
    iod = float(np.linalg.norm(lm[263] - lm[33]))
    return mouth_c, mouth_w, mouth_h, irisL, irisR, iod


def neural_mask(shape, lm, dilate=15, feather=9):
    m = np.zeros(shape[:2], np.uint8)
    mouth_c, mouth_w, mouth_h, irisL, irisR, iod = face_metrics(lm)
    cv2.ellipse(m, tuple(mouth_c.astype(int)),
                (int(0.70 * mouth_w), int(mouth_h / 2 + 18)), 0, 0, 360, 255, -1)
    for c in (irisL, irisR):
        cv2.ellipse(m, tuple(c.astype(int)),
                    (int(0.20 * iod), int(0.10 * iod)), 0, 0, 360, 255, -1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1,) * 2)
    m = cv2.dilate(m, k)
    m = cv2.GaussianBlur(m, (0, 0), feather).astype(np.float32) / 255.0
    return m[..., None]


def smooth_causal(L, win=5):
    """Trailing moving average per point. Kills jitter, adds ~(win/2)/25s lag."""
    w = min(win, len(L))
    ker = np.ones(w) / w
    S = np.stack([np.apply_along_axis(
        lambda c: np.convolve(np.r_[np.repeat(c[0], w - 1), c], ker, "valid"), 0, L[..., i])
        for i in range(2)], -1)
    return S


# ---------- VAD gate with hangover ----------

def vad_segments(wav_path, fps=FPS, thr=0.02, hangover_s=1.0):
    import wave
    with wave.open(str(wav_path), "rb") as w:
        n, fr, raw = w.getnframes(), w.getframerate(), w.readframes(w.getnframes())
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if a.ndim > 1:
        a = a.mean(1)
    per = int(fr / fps)
    e = np.array([np.abs(a[i * per:(i + 1) * per]).mean() for i in range(len(a) // per)])
    voiced = e > thr
    hold = int(hangover_s * fps)
    gate, cool = [], 0
    for v in voiced:
        cool = hold if v else max(0, cool - 1)
        gate.append(bool(v or cool > 0))
    segs, s = [], None
    for i, g in enumerate(gate + [False]):
        if g and s is None:
            s = i
        elif not g and s is not None:
            segs.append([s, i - 1])
            s = None
    return segs, [round(float(x), 4) for x in e]


# ---------- demo ----------

def vram_used():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10).stdout.strip()
        return int(o.split()[0])
    except Exception:
        return -1


def main_demo(ref_path=None, tag="demo"):
    import morph_continuous as mc
    out_mp4 = HERE / f"hybrid800_{tag}.mp4"
    out_metrics = HERE / f"metrics_{tag}.json"
    vram0 = vram_used()
    det = make_landmarker()
    cap = cv2.VideoCapture(str(NEURAL512))
    fr512, n = [], 0
    t_det = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        lm = detect(det, fr)
        t_det.append((time.perf_counter() - t) * 1000)
        assert lm is not None, f"no face in neural frame {n}"
        fr512.append((fr, lm))
        n += 1
    cap.release()
    N = len(fr512)
    L = smooth_causal(np.array([lm for _, lm in fr512]))

    por = cv2.imread(str(ref_path or PORTRAIT))
    p_lm = detect(det, por)
    assert p_lm is not None, "no face in photographic reference"
    photo800 = cv2.resize(por, (800, 800), interpolation=cv2.INTER_LANCZOS4)
    photo_lm800 = p_lm * (800.0 / por.shape[1])

    segs, _ = vad_segments(AUDIO)
    print("VAD segments (hangover 1.0s):", segs)

    vw = cv2.VideoWriter(str(HERE / "_c_tmp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (800, 800))
    t_p1, t_p2, t_blend, comps = [], [], [], []
    prev = None
    flick = []
    for i, (fr, _) in enumerate(fr512):
        lm800 = (L[i] * (800.0 / 512.0)).astype(np.float64)
        neu800 = cv2.resize(fr, (800, 800), interpolation=cv2.INTER_LANCZOS4)
        # P1 mesh warp
        t = time.perf_counter()
        mA, _ = mc.build_maps(photo_lm800.astype(np.float64), lm800, 1.0, (800, 800, 3))
        warped = cv2.remap(photo800, mA, None, cv2.INTER_LINEAR)
        t_p1.append((time.perf_counter() - t) * 1000)
        # P2 affine warp (timed alternative)
        t = time.perf_counter()
        M2, _ = cv2.estimateAffinePartial2D(photo_lm800[STABLE].astype(np.float32),
                                            lm800[STABLE].astype(np.float32), method=cv2.LMEDS)
        aff = cv2.warpAffine(photo800, M2, (800, 800), flags=cv2.INTER_LINEAR)
        t_p2.append((time.perf_counter() - t) * 1000)
        # composite (P1 base for the demo)
        t = time.perf_counter()
        m = neural_mask((800, 800, 3), lm800)
        comp = (warped.astype(np.float32) * (1 - m) + neu800.astype(np.float32) * m)
        t_blend.append((time.perf_counter() - t) * 1000)
        out = np.clip(comp, 0, 255).astype(np.uint8)
        comps.append(out)
        vw.write(out)
        if prev is not None:
            skin = (1 - m[..., 0] > 0.9)
            flick.append(float(np.abs(out.astype(np.float32)[skin]
                                      - prev.astype(np.float32)[skin]).mean()))
        prev = out
    vw.release()
    # mux original audio
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(HERE / "_c_tmp.mp4"),
                    "-i", str(AUDIO), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(out_mp4)], check=True)
    (HERE / "_c_tmp.mp4").unlink()

    # sharpness: C vs B(->800) vs A(->800), same frame idx
    def sharp(img):
        return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    capB = cv2.VideoCapture(str(REF768))
    bfr = [capB.read()[1] for _ in range(N)]
    capB.release()
    idx = [10, 40, 70, 100, 120]
    sc = [sharp(comps[i]) for i in idx]
    sb = [sharp(cv2.resize(bfr[i], (800, 800), interpolation=cv2.INTER_LANCZOS4)) for i in idx]
    sa = [sharp(cv2.resize(fr512[i][0], (800, 800), interpolation=cv2.INTER_LANCZOS4)) for i in idx]
    # strip: rows A(upscaled), B, C at native-ish widths
    rows = []
    for i in idx:
        a = cv2.resize(fr512[i][0], (800, 800), interpolation=cv2.INTER_LANCZOS4)
        b = cv2.resize(bfr[i], (800, 800), interpolation=cv2.INTER_LANCZOS4)
        rows.append(np.hstack([a, b, comps[i]]))
    strip = np.vstack(rows)
    for j, tag in enumerate([f"A512 f{i}" for i in idx]):
        pass
    cv2.putText(strip, "A 512-neural (upscaled) | B 768-neural | C 800-hybrid",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.imwrite(str(STRIP), strip)

    vel = np.abs(np.diff(L, axis=0))
    metrics = {
        "frames": N, "fps": FPS, "out": str(out_mp4.name),
        "reference": str(ref_path or PORTRAIT),
        "detect_ms_mean": round(float(np.mean(t_det)), 2),
        "p1_warp_ms_mean": round(float(np.mean(t_p1)), 1),
        "p1_warp_ms_p95": round(float(np.percentile(t_p1, 95)), 1),
        "p2_affine_ms_mean": round(float(np.mean(t_p2)), 3),
        "blend_ms_mean": round(float(np.mean(t_blend)), 2),
        "p2_total_est_ms": round(float(np.mean(t_det) + np.mean(t_p2) + np.mean(t_blend)), 2),
        "budget_ms": 11.25, "p2_in_sequential_budget": bool(
            float(np.mean(t_det) + np.mean(t_p2) + np.mean(t_blend)) <= 11.25),
        "vram_before_MB": vram0, "vram_after_MB": vram_used(),
        "sharpness_C": [round(x, 1) for x in sc],
        "sharpness_B_up800": [round(x, 1) for x in sb],
        "sharpness_A_up800": [round(x, 1) for x in sa],
        "temporal_skin_flicker_mean": round(float(np.mean(flick)), 3),
        "landmark_vel_p95_px800": round(float(np.percentile(vel, 95) * (800 / 512)), 3),
        "vad_segments": segs, "internal_switches": max(0, len(segs) - 1),
    }
    out_metrics.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def main_selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail) if detail else ""))
        ok = ok and bool(cond)

    # identity: morph(img,img,lm,lm,1) == img
    sys.path.insert(0, str(FDIR / "app"))
    import morph_continuous as mc
    rng = np.random.default_rng(0)
    img = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    gg = np.linspace(4, 60, 478)
    lm = np.stack([gg, gg[::-1] * 0.9 + 4], 1)  # 478-pt topology (STABLE idx valid)
    mA, _ = mc.build_maps(lm, lm, 1.0, img.shape)
    back = cv2.remap(img, mA, None, cv2.INTER_LINEAR)
    check("warp-identity", np.abs(back.astype(int) - img.astype(int)).max() <= 1,
          f"maxdiff={np.abs(back.astype(int) - img.astype(int)).max()}")
    # VAD: tone-silence-tone with hangover merges; long silence splits
    import wave as wv
    sr = 16000
    tone = (np.sin(2 * np.pi * 440 * np.arange(sr) / sr) * 20000).astype(np.int16)
    sil = np.zeros(sr, np.int16)
    p = HERE / "_t.wav"
    with wv.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.r_[tone, np.zeros(sr // 2, np.int16), tone].tobytes())
    segs, _ = vad_segments(p, hangover_s=1.0)
    check("vad-hangover-merges", len(segs) == 1, segs)
    with wv.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.r_[tone, np.zeros(sr * 2, np.int16), tone].tobytes())
    segs2, _ = vad_segments(p, hangover_s=1.0)
    check("vad-long-silence-splits", len(segs2) == 2, segs2)
    p.unlink()
    # mask builder runs on synthetic landmarks
    lm478 = np.zeros((478, 2))
    lm478[:, 0] = 400 + 100 * np.sin(np.linspace(0, 6.28, 478))
    lm478[:, 1] = 400 + 120 * np.cos(np.linspace(0, 6.28, 478))
    m = neural_mask((800, 800, 3), lm478)
    check("mask-shape", m.shape == (800, 800, 1) and 0 < m.mean() < 1, f"mean={m.mean():.3f}")
    print("SELFTEST " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(main_selftest())
    elif "--demo" in sys.argv:
        ref = None
        tag = "demo"
        for i, a in enumerate(sys.argv):
            if a == "--ref" and i + 1 < len(sys.argv):
                ref = sys.argv[i + 1]
            if a == "--tag" and i + 1 < len(sys.argv):
                tag = sys.argv[i + 1]
        main_demo(ref, tag)
    else:
        print("use --selftest or --demo")
        sys.exit(2)
