# Checkpoint 1 — Extraction + Landmarks + Level-1/2a Idle (measured)

Date: 2026-12-05. No RIFE/torch installed. Originals in `assets/` untouched (timestamps 03:21).

## 1. Extraction (`tools/01_extract.py`)

- 722 + 240 + 145 = **1107 video frames + 1 portrait analysis copy = 1108 files**
- Wall **7.4 s**, output **89.9 MB** JPG (lossy — explicitly not lossless)
- Filenames 0-indexed to match `frame_index`/timestamp (`*_f000000.jpg` …)
- `gemini_*`: center `crop=720:720:280:0` (removes blurred pillarbox) → lanczos to 960
- `vaxNU`: lanczos 544→960 for analysis copy only; native retained in `assets/`
- RAM delta **+126 MB** during run (bounded, ffmpeg streams; 12 GB available)
- Contact sheets: `library/thumbnails/contact_*.jpg` — identity consistent, lighting stable

## 2. Landmarks (`tools/02_landmarks.py`, Face Landmarker task `models/face_landmarker.task` 3.6 MB)

- **1108/1108 faces detected, 0 missed**, 478 pts + 52 blendshapes + 4×4 matrix each
- Wall **13.8 s → 80 fps** (CPU XNNPACK, no GPU), storage **7.5 MB** (.npz)
- Overlays: `library/thumbnails/overlay_*` — tracks eyes/nose/lips/jaw well incl. open mouth, teeth smile, brow raise
- Blendshape stats (raw, indicators only — not identity proof):
  jawOpen p50 0.003 / p90 0.175; smile>0.5: conv 125, gemini 106/240, vaxNU 39; blink>0.5: 52f (~12 blinks)
- browUp baseline high (p50 0.49) — use relative changes, not absolutes

## 3. Level-1 library (`tools/03_segments.py`)

- **35 clips**: 13 idle/listening (**23.5 s** from primary alone), 12 blinks, 5 speaking-ref, 5 smile-offers
- 13 silent runs ≥0.5 s incl. 80f/98f long listening stretches — no forced cross-source edges
- speaking bursts tagged and **excluded from idle preview** (no silent mouthing)
- `library/clips.json` + `library/metrics.csv` preserve raw + derived

## 4. Renderer bench (photographic only)

- 960×960 crossfade **0.16 ms** (budget 41.7 ms) — PASS, 260× headroom
- JPG decode **2.81 ms** — 24 fps trivially sustainable; VRAM 0 for preprocessing path
- Viewer: `app/viewer.py` (PySide6) imports OK, 35 clips loaded; `P` = clean 1:1, `ESC` exits

## 5. 30 s idle preview (`tools/04_preview.py`, Levels 1+2a only)

- `measurements/preview_idle_30s_h264.mp4`: **720f, 30.00 s, 960×960, 24 fps, 20.9 MB**, built in **5.0 s**
- Method: shuffle 13 listening clips → 16 segments (3 repeats to stretch 23.5→30 s, disclosed), 6f crossfades
- Stills audit: all silent, varied micro-expression, no ghosting in samples, identity preserved
- **Needs owner motion review**: stills cannot prove absence of pops/ghosting at boundaries

## 6. Honest limitations

- Pool is 23.5 s stretched to 30 s — some repetition unavoidable in v1; larger capture needed for true non-repeating 30 s
- Crossfade will ghost on large mouth/teeth jumps — mitigated by silent-only selection, not solved
- `gemini`/`vaxNU` not used in this preview — must earn inclusion via compatibility test
- Blendshape thresholds (e.g. speaking_like>0.15) are heuristics validated only on samples
- No mesh warp / flow / RIFE in this build per progressive authorization

## 7. Next (awaiting owner visual judgment)

1. Owner watches `measurements/preview_idle_30s_h264.mp4` + `QT_QPA_PLATFORM=xcb venv/bin/python app/viewer.py` (P for clean mode)
2. If crossfades visibly ghost → propose Level-2 mesh warp (OpenCV only, no new deps)
3. If warp still fails → request RIFE approval with side-by-side evidence
4. Record 70%-natural ratings with sample size/method before claiming success
