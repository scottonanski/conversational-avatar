# Checkpoint 4 — Expanded listening library (renderer unchanged)

No RIFE/torch/new deps. No new interpolation. All prior evidence preserved.

## 1. New assets (independently verified, not assumed)

| | listening_30s | listening_30s_new |
|---|---|---|
| Res / fps / frames | 544×544 / 24 / 722 | 544×544 / 24 / 722 |
| Duration | 30.083 s | 30.083 s |
| Audio | none (single video stream) | none |
| File | 6.3 MB | 5.9 MB |
| Content | calm closed-lip listening | calm closed-lip listening |

Per-pixel native sharpness (Laplacian var, 24 native-res samples): listening 404/410,
conversation_30s 244, vaxNU 356, gemini 200. The 544 sources are the crispest per-pixel
material we hold — fewer pixels, better pixels. Upscaling cannot add detail (see §4).

## 2. Automatic cut detection (new, all sources)

`tools/02_landmarks.py::detect_cuts` — MAD>8 & >5x local median, OR landmark jump >5x
local & >0.010 absolute (floors stop blinks tripping the ratio arm). Bounded scan.

| Source | Cuts | MADs |
|---|---|---|
| conversation_30s | [360,361] 16.5 | — |
| listening_30s | [360,361] 17.0 | — |
| listening_30s_new | [263,264] 9.7, [329,330] 20.3, [360,361] 13.0 | — |
| gemini, vaxNU | none | — |

CORRECTION to Checkpoints 1–3: conversation_30s itself contains a join at 360/361 that
we never scanned for. Audited: none of our CKPT1–3 clips crossed it (closest run ended
337; post-cut clips start ≥361), so prior results stand, but the omission is recorded.
No graph sequence may cross any cut; runs split at boundaries (both listening files
contribute whole 15 s halves: [0,360] and [361,721]).

## 3. Listening classifier (tightened per Checkpoint 3)

Expressive gate: smile>0.5, vel<0.02 (was 0.03), ap<0.08 (was 0.12). Result over 2551
classified frames: relaxed 1750, expressive 35, speech 766. The old [364-412]-type leak
is starved out (expressive 112→35). 26 graph-eligible windows (≥20f), 55.0 s pool —
7.5x the Checkpoint 3 strict pool. Pool composition: both listening files dominate;
primary conversational windows scored uncompetitively and were selected zero times
(no forced mixing — the graph genuinely preferred the new material).

## 4. Resolution finding (measured, owner question answered)

E2 (expanded order @960, 544 sources upscaled): output sharpness 61.
E3 (same order @544, native): output sharpness 316. Ratio ≈ 5x.
E2 file 13 MB vs E3 5.6 MB. Decode 2.06 ms @960 vs 0.78 ms @544 (budget 41.7 ms).
Mixing 544 sources into a 960 pipeline measurably softens (upscale + recompress tax);
the consistent-resolution E3 preserves native crispness. E1/E2 strips still read as
clean listening at a glance — the loss shows on close inspection (eyelashes, hair
strands, skin pore texture). Recommendation: master at source-native resolution per
asset; never upscale soft sources into a hero timeline.

## 5. Previews (Checkpoint 3 adaptive renderer: crossfade if jump<9px else morph)

| | E1 listening-only @960 | E2 expanded @960 | E3 expanded @544 |
|---|---|---|---|
| Order | 8 longest listening windows | graph path (10 windows) | = E2 order |
| Frames | 720 / 30.0 s | 720 / 30.0 s | 720 / 30.0 s |
| Synthetic transitions | 7 | 8 (rendered; path holds 9) | 8 |
| Unique pairs / repeats | 7 / 0 | 8 / 0* | 8 / 0* |
| Rejected edges (graph-wide) | — | 42 unavailable | — |
| Bridge mix | 4 xfade / 3 morph | 3 xfade / 5 morph | 3 xfade / 5 morph |
| Render cost | 8.7 s | 9.6 s | 4.2 s |

*Zero repeats inside the 30 s: the pool finally exceeds the duration. Repeats would
only recur past ~55 s. 42 graph-wide rejections are incompatible pairs correctly
excluded, not failures.

## 6. Remaining artifacts (honest)

- E2 @960 softness (measured above) — pipeline artifact, not a renderer bug; E3 is the fix.
- vaxNU/gemini still unselected (scores uncompetitive) — smiling-library gap remains
  until purpose-generated smiling footage arrives (categories.yaml ready).
- 70% human rating still pending owner protocol (now feasible: 7–8 unique pairs,
  no repeats confounding the sample).
- Primary conversational pool effectively retired for idle — correct outcome, recorded.
