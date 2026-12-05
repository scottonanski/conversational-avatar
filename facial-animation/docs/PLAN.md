# Photorealistic Facial Animation — Implementation Plan (for approval)

> Status: PROPOSAL ONLY — no code written, no dependencies installed.
> Working directory: `facial-animation/` (self-contained).
> Sources (immutable): `assets/portrait.png`, `assets/conversation_30s.mp4`,
> `assets/gemini_generated_video_a689f19c.mp4`, `assets/vaxNU.mp4`.

## 0. Measured facts (not guesses)

All measurements taken with local `ffprobe` / `ffmpeg`, sources unmodified.
Thumbnails extracted to `/tmp` only for visual inspection.

| Asset | Resolution | FPS | Frames | Duration | Size | Notes from visual inspection |
|---|---|---|---|---|---|---|
| `conversation_30s.mp4` (primary) | 960×960 square, H.264 yuv420p | 24 | 722 | 30.08 s | 23.5 MB | Frontal talking woman, mouth/eye/head micro-motion, plain light background. Core idle+speech-viseme library source. |
| `gemini_generated_video_a689f19c.mp4` | 1280×720 (16:9 container) | 24 | 240 | 10.03 s | 4.0 MB | **Pillarboxed**: true content is ~vertical-center portrait with blurred side-fill to make 16:9. Mid-frame shows broad smile with teeth. Must center-crop to ~720×720 or 405×720 before use. Lower effective resolution. |
| `vaxNU.mp4` | 544×544 square, H.264 | 24 | 145 | 6.04 s | 1.6 MB | Most expressive: neutral → lip-purse/kiss → open smile → teeth smile, visible brow raise + forehead wrinkles. Best supplementary expression set. Lowest resolution. |
| `portrait.png` | 1254×1254 RGB | — | 1 | — | 2.2 MB | Highest-quality still, neutral direct gaze. Reference texture + identity anchor. Not directly animatable without reenactment (out of scope). |
| **Total motion** | — | 24 everywhere | **1107 frames** | ~46 s | ~31 MB sources | Consistent identity/styling across all (black hair, green eyes, makeup, necklace, plain bg). Lighting consistent soft studio. Expected AI wobble: hair flicker, teeth/eye asymmetry frame-to-frame. |

Hardware verified:

- GPU: NVIDIA GeForce RTX 3080, 10240 MiB, driver 595.99.02
- CPU: Intel i7-10700K, 16 threads
- RAM: 30 Gi (11 Gi available at inspection time), Swap heavily used — keep RAM budget < 12 GB during preprocessing
- Python: 3.14.4 system (`numpy` 2.3.5, `pillow` 12.1.1 present, **no** `cv2` / `mediapipe` / `torch` yet)
- `ffmpeg`/`ffprobe` 8.0.1 present

Implication: everything below must live in an isolated `venv/` inside `facial-animation/`.
System Python 3.14 is very new — MediaPipe / some wheels may lack 3.14 builds. Plan includes a
fallback to Python 3.11 via `uv`/`deadsnakes` **inside** the project dir if needed (still self-contained, no Docker).

## 1. Proposed architecture

```
facial-animation/
├── assets/                 # IMMUTABLE originals (never written to by code)
├── docs/
│   └── PLAN.md             # this file
├── configs/
│   └── settings.yaml       # resolutions, paths, thresholds (single source of truth)
├── tools/                  # OFFLINE preprocessing (expensive once, cheap at runtime)
│   ├── 01_extract.py       # ffmpeg → library/frames/*.jpg + frames.json (index, timestamp, res, fps)
│   ├── 02_landmarks.py     # face mesh + head pose + derived metrics → landmarks/*.npz + metrics.parquet
│   ├── 03_segments.py      # auto-segment clips (blink, gaze, smile, nod) + manual curation → clips.json
│   ├── 04_transitions.py   # compatibility scoring + RIFE/flow precompute → transitions.json
│   └── 05_measure.py       # preprocessing time, storage, RAM/VRAM logging → measurements/
├── library/                # GENERATED (git-ignored heavy data, but with JSON sidecars kept)
│   ├── frames/             # normalized square JPGs (e.g. 960×960 q95) + native-res originals reference
│   ├── landmarks/
│   ├── clips.json
│   ├── graph.json          # motion graph: nodes=clips, edges=compatible transitions
│   └── thumbnails/
├── app/                    # REALTIME lightweight viewer (cheap ops only)
│   ├── viewer.py           # browse, overlay, preview, compare, randomize, clean 1:1 mode
│   └── renderer.py         # crossfade + mesh-warp + precomputed flow blend (OpenCV/NumPy; OpenGL texture path optional)
├── measurements/           # CSV + PNG plots + notes (fps, frame times, VRAM, visual scores)
├── venv/                   # isolated env (not committed)
├── requirements.txt
└── README.md
```

Two-phase split (key to meeting the VRAM/weight constraint):

1. **Offline (heavy, once):** extraction, landmarking, segmentation, flow/RIFE interpolation,
   compatibility graph. May use GPU briefly. Accept minutes–hours.
2. **Online (light, always):** play back JPG sequences, crossfade / mesh-warp / pre-blended
   morph frames, traverse motion graph. Target: < 2 GB VRAM, < 4 GB RAM, 24–30 fps at 960²
   on RTX 3080 alongside other workloads. No generative model in the loop.

## 2. Dependencies (proposed, minimal, all free/offline, no cloud, no Docker)

Isolated `venv/` + `pip install -r requirements.txt`. Pinned versions in file after approval.

| Purpose | Choice | Why | Fallback |
|---|---|---|---|
| Video I/O | `ffmpeg` (system) + `imageio-ffmpeg` or subprocess | Already present, bit-exact frame extraction | — |
| Image/numeric | `numpy`, `pillow`, `scipy`, `pandas`/`pyarrow` | Standard, light | — |
| Landmarks + head pose | **MediaPipe Face Mesh (478 pts)** via `mediapipe` | Free, offline, CPU-realtime, proven on AI faces, gives eyes/brows/mouth/iris needed for Stage-1 metrics | `insightface` (heavier) or `dlib` 68-pt (coarser, license OK) if MediaPipe fails on 3.14 |
| Geometric warp | `opencv-python-headless` (Delaunay + affine per-triangle) | Classic mesh deformation, CPU-cheap, no GPU needed | Pure `scipy`/`skimage` if OpenCV wheel issue |
| Optical flow (baseline) | OpenCV Farneback / DIS | CPU, zero new deps | — |
| Learned interpolation | **RIFE (Real-Time Intermediate Flow Estimation)** — local checkpoint, MIT-licensed | Runs ~real-time at 960² on RTX 3080 (~30–60 fps reported), ~10–50 MB weights, no large generative video model, huge quality jump over crossfade for mouth/eye transitions | Skip to flow+warp only if RIFE underperforms; never a Stable-Diffusion / SVD-class model |
| GUI | **PySide6 (Qt) + OpenGL texture widget** | Single-process local app, hardware texture sampling, easy 1:1 square viewport + debug panels + clean preview toggle | `DearPyGui` (lighter, faster to build) or Flask+vanilla-JS local page (zero Qt install) — decide at build time based on wheel availability |
| Metrics/plots | `scikit-image` (SSIM), `matplotlib` | Transition quality numbers + report plots | LPIPS via `torch` only if cheap; otherwise SSIM + landmark distance + human rating |
| Torch (only for RIFE) | `torch` CUDA 12.x wheel | Needed for RIFE inference; kept out of realtime path (precompute blends offline) | ONNX-RIFE + `onnxruntime-gpu` if torch too heavy |

What we will **not** pull in: Docker, cloud APIs, paid services, live diffusion/talking-head
generators (SadTalker/Wav2Lip/SVD/Runway-class) in the render loop. RIFE is a small
interpolator, not a generator — consistent with “no large real-time generative video model.”

Python-version risk: if `mediapipe`/`onnxruntime` lack `cp314` wheels, create `venv/` with
Python 3.11 (`uv python install 3.11 --install-dir ./.python` inside project) and document it.
No system-wide changes.

## 3. Processing pipeline (maps to brief Stages 1–4)

### Stage 1 — Asset extraction & analysis (`01_extract.py`, `02_landmarks.py`)

1. `ffprobe` record per source: identity label, frame index, timestamp (`i/24`), native res, fps,
   codec → `library/frames.json`.
2. Extract **every frame** losslessly-ish: JPG q95 normalized square + keep native mapping.
   - `conversation_30s`: direct 960×960.
   - `gemini_*`: detect pillarbox (blurred side bands) → center-crop usable portrait column,
     then square-crop/pad to 960. Log crop box in JSON so it is reproducible.
   - `vaxNU`: upscale 544→960 with `lanczos` **only for analysis copy**; keep native 544 for provenance.
3. Normalize for analysis: face-align (similarity transform on eye centers) to common
   inter-ocular distance; retain both `aligned/` and `native/` paths.
4. MediaPipe Face Mesh per frame → 478 2D/3D pts + iris. Derive brief’s metrics deterministically:
   head pose (solvePnP: yaw/pitch/roll), eye openness (EAR), blink flag, gaze proxy
   (iris-center vs eye-corner), brow height + asymmetry, mouth openness (MAR), lip rounding/purse,
   jaw drop, smile intensity (mouth-corner pull + teeth-pixel ratio). Store per-frame row.
5. Artifact flags (automatic + spot-check): no-face, multi-face, landmark jitter spike,
   global SSIM dip vs neighbor (cut/wobble), identity embedding cosine drift (cheap ArcFace-tiny
   or MediaPipe-free fallback: face-crop SSIM), exposure shift. Output `metrics.parquet` +
   `flags.csv`. Human-readable contact sheets for audit.
6. Portrait: landmarks + texture reference only; not morphed directly in v1.

Estimated scale: 1107 frames → ~250–350 MB JPG q95 at 960² + ~15 MB landmarks + metrics.
Preprocessing estimate: extraction ~1–2 min, MediaPipe CPU ~10–30 fps → ~1–5 min total.
Measured and logged by `05_measure.py`.

### Stage 2 — Facial motion library (`03_segments.py`)

- Auto-propose clips from metric signals: blink (EAR dip 3–8 frames), gaze shift (iris delta),
  smile ramp (corner-pull slope), brow raise (brow-height + forehead-wrinkle edge energy),
  nod/tilt (pitch/roll slope), mouth-open/close cycles (MAR peaks in primary video).
- Preserve **sequences**, not just stills: each clip = `start_frame..end_frame` + source id +
  entry/exit landmark vectors + head-pose + dominant motion direction.
- Curator pass in viewer (keyboard accept/reject, rename) → `clips.json` with tags:
  `neutral, listening, blink, gaze-left/right/up/down, subtle-smile, broad-smile,
  brow-raise, thoughtful, tilt, nod, mouth-open/oo/ee...`.
- Target library v1: 15–30 clips (mostly from `conversation_30s`, 3–6 from `vaxNU`,
  1–3 smiles from de-pillarboxed `gemini_*`).

### Stage 3 — Transition experiments (`04_transitions.py` + viewer compare)

For candidate pairs (same-head-pose bucket first):

1. **A: crossfade** (alpha blend N frames) — baseline. Expect ghosting on teeth/eyes.
2. **B: mesh warp** — Delaunay triangulation of 68 subset landmarks, per-triangle affine
   warp both endpoints to mean shape, then crossfade. Removes doubling, may rubber-sheet mouth.
3. **C: flow/RIFE** — RIFE interpolate N intermediates (offline) or DIS/Farneback warp-blend.
   Best mouth/teeth handling; costs GPU offline, free at runtime (just play precomputed frames).

Compatibility score per pair (for graph edges):

```
cost = w1*landmark_RMS + w2*headpose_dist + w3*mouth_shape_dist
     + w4*appearance_SSIM + w5*direction_penalty(entry/exit velocity mismatch)
```

Keep edges under threshold → `graph.json` (nodes=clips, edges=allowed transitions with
method + duration + cost). Report failures openly: teeth ghosting, hair swim, identity drift
cases get flagged `unsuitable` with examples.

### Stage 4 — Interactive visual prototype (`app/viewer.py`, `app/renderer.py`)

Single local app, two modes:

- **Lab mode:** filmstrip browser (3 sources + portrait ref), landmark overlay toggle,
  clip list + tag filter, A/B interpolation compare (A/B/C side-by-side), duration slider
  (3/6/12 frames @24fps), randomized continuous play, idle/listening preset loop.
- **Clean preview mode (key `P`):** only the woman, square 1:1 viewport, black surround,
  no text/controls over face. ESC exits. This is the 30-second “does she feel present?” test.

Runtime renderer does only: JPG decode → (optional affine mesh warp, precomputed LUT) →
alpha/flow blend → OpenGL blit. Target measured: ≥24 fps @960², p95 frame time < 42 ms,
VRAM < 2 GB, no Python GIL stalls (preload next clip in thread).

## 4. Rendering approach (why this stays light)

- Textures are **photographs**, never synthesized at runtime. GPU does what it is good at:
  texture sampling + quad/triangle rasterization.
- All heavy flow (RIFE) is **precomputed** into short transition banks (e.g. 6-frame bridges).
  Runtime just plays them — deterministic, cheap, debuggable.
- Mesh warp uses a fixed 100-triangle face mask; background/hair crossfade only (avoids
  hair rubber-sheeting, the most visible artifact in early tests).
- No per-frame neural net in the loop → coexists with other RTX 3080 workloads.

## 5. Measurements (brief compliance)

`tools/05_measure.py` + `measurements/` log every run:

- Preprocessing: wall time per stage, peak RSS, GPU util/VRAM (via `nvidia-smi` poll),
  asset storage (sources vs `library/` MB), frame counts.
- Runtime: fps, mean/p95 frame time, CPU%, GPU%, VRAM, dropped frames over 60 s idle loop.
- Quality: per-transition SSIM/PSNR + landmark-jitter + human pass/fail + notes
  (“ghost teeth”, “hair swim”, “good”). Blind-ish A/B: raw clip vs reassembled loop.
- Honest failure log: unsuitable pairs, pillarbox loss, low-res limits of `vaxNU`,
  MediaPipe misses — reported, not hidden.

## 6. Expected limitations (stated up front)

1. **Head rotation is narrow** (near-frontal in all sources). Profile views / large nods will fail
   or require rejecting those edges. Graph will be frontal-only in v1.
2. **Teeth/mouth interiors** interpolate worst (crossfade ghosts, warp stretches). Mitigation:
   prefer same-mouth-shape transitions; RIFE helps but does not invent correct teeth.
3. **Hair/background swim** from generative wobble. Mitigation: mask warp to inner face,
   crossfade hair/bg.
4. **`gemini_*` effective resolution** is lower after de-pillarboxing (~½ of 720p usable).
   Use for smiles only; do not upscale as hero texture.
5. **`vaxNU` 544²** is soft at 960 display. Acceptable for small-motion inserts; flag if visibly soft.
6. **Portrait ≠ video identity lighting** at pixel level — portrait is reference, not a rigged
   frame in v1. True single-image reenactment is explicitly out of scope.
7. **30 s non-repeating idle is hard** from ~46 s of source with overlapping poses. v1 success =
   30 s without obvious jump/ghosting; some micro-repetition is acceptable if not noticeable.
   Full “never repeats” requires a larger graph (future capture, not this prototype).

## 7. How the hypothesis will be tested (DON’T GUESS. MEASURE.)

- **H1 (atlas + interpolation suffices):** ≥70% of within-pose transitions rated “natural”
  in blind review, and a 30 s randomized idle+listening loop plays without a visible pop
  (p95 landmark-velocity spike < 2× median). Measured in viewer + `measurements/`.
- **H2 (lightweight realtime):** sustained ≥24 fps @960², < 2 GB VRAM, < 4 GB RAM during
  clean preview on the specified RTX 3080 box while logging. Measured, not asserted.
- **Falsification:** if mesh+flow still ghosts teeth/eyes on most cross-clip jumps, or graph
  is disconnected (no compatible entry/exit pairs across sources), we report that the
  prerecorded-atlas approach needs denser capture / different source, rather than papering
  over it with a generative model.

## 8. Approval gate (do not proceed until confirmed)

Please confirm (or amend):

1. Dependency choices: MediaPipe + OpenCV + RIFE + PySide6 (with 3.11 fallback if 3.14 wheels missing)?
2. De-pillarbox `gemini_*` and upscale `vaxNU` analysis copies as described, originals untouched?
3. Disk budget ~1 GB for `library/` + `measurements/` acceptable?
4. Viewer in PySide6 vs browser-local page — preference?
5. Success bar for v1: 30 s clean preview “alive” test + numbers above — agreed?

On approval, step 1 is: create `venv/`, pin `requirements.txt`, run `01_extract.py` on copies
only, and report measured timings + storage + first contact sheets before any landmark/model work.
