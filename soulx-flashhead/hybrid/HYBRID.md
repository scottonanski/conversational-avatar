# Hybrid experiment — 512-neural motion + photographic detail → 800²

> **VERDICT 2026-12-05: FAILED — visual-quality hypothesis rejected by human
> review.** Sharpness improved (C 404–451 vs B 81–133) but the composites
> are visually unacceptable: portrait reference leaves a "muzzle" seam
> around open mouths; open-mouth reference bakes чужой expression and goes
> soft. Sharpness ≠ photorealism. Implementation and evidence preserved
> below; multi-reference compositing and pipeline optimization are
> explicitly NOT pursued. Native 768² FlashHead remains the visual
> benchmark.

Date: 2026-12-05. Hypothesis: **generate motion, reuse appearance.**
No new dependencies (cv2, numpy, scipy, mediapipe, ffmpeg only).
No existing files touched; all outputs under `hybrid/`.

## Method

Per frame: MediaPipe landmarks on 512² neural frame (IMAGE mode, causal
trailing-average smoothing win=5) → warp single photographic reference to
neural geometry → paste neural mouth+eyes under feathered ellipse mask
(anchors: lips 13/14, corners 61/291, eye outers 33/263, irides 468-477 —
no `solutions` import exists in mediapipe 1.3.0 here, so regions are
geometric, documented in code).

- **P1 (quality):** full Delaunay mesh warp (`morph_continuous.build_maps`,
  t=1.0) at 800². Offline cost accepted for the demo render.
- **P2 (realtime candidate):** single global-affine warp from STABLE points
  + same composite. Timed against the 11.25 ms/frame sequential budget.
- **VAD gate** (energy thr 0.02, hangover 1.0 s): hybrid runs continuously
  over voiced spans; photographic idle takes over only after sustained
  silence. Demo audio gated as ONE segment [9,121], zero internal switches.

## Demonstrations (identical portrait + identical speech audio, md5-verified)

| | File | Res | Source |
|---|---|---|---|
| A | `../outputs/flash512_speech.mp4` (existing, untouched) | 512² | cuDNN Q8 4-step |
| B | `../outputs/flash768_speech.mp4` (existing, untouched) | 768² | same, visual reference |
| C | `hybrid/hybrid800_demo.mp4` (new) | 800² | P1 + portrait still ref |
| C2 | `hybrid/hybrid800_openref.mp4` (new, variant) | 800² | P1 + open-mouth library frame 110 ref |

`compare_ABC.png`: A(upscaled)/B/C strips. `compare_C_C2.png`: C vs C2.

## Measured results (`metrics_demo.json`, `metrics_openref.json`)

- **Detail:** sharpness C 404–451 ≈ native photographic range (portrait
  404–410 per Checkpoint 4) vs B-up800 81–133 vs A-up800 27–45.
  C2 137–149 (video-frame softness + warp blur). Sharpness is an indicator
  only (gameable — Checkpoint 3); strips carry the visual claim.
- **Cost:** detect 9.1 ms + P1 warp 174 ms (p95 181) — offline only.
  P2 affine 0.5 ms + blend 13.2 ms → **P2 total 22.9 ms > 11.25 ms budget.**
  Sequential realtime FAILS; detect and mask-build dominate, not the warp.
  Pipelined budget (GPU infers chunk N+1 while CPU composites chunk N:
  40 ms/frame) fits P2 as-measured, but the threaded pipeline is NOT built.
- **VRAM:** 1467 → 1413 MB (noise; compositing is CPU-only, ~0 delta).
- **Temporal:** skin-region flicker mean 1.9 (C) / 1.3 (C2); landmark
  velocity p95 3.8 px@800. Single static reference + smoothed landmarks =
  no flicker/jump/slide by construction; numbers attached, not claimed.
- **A vs B alignment caveat:** independent diffusion runs diverge in exact
  expression timing (B blinks where A/C don't at same index). Same-index
  cross-run comparison is approximate — disclosed, not hidden.

## Honest artifacts

1. **C mouth seam ("muzzle"):** neutral portrait stretched to open-mouth
   geometry leaves a visible blend boundary on wide mouths (strip rows 1–2).
2. **C2 bakes reference expression:** open-mouth frame's forehead wrinkles
   persist through all frames; integration better, detail worse.
3. Reference choice is a detail-vs-integration tradeoff; single-reference
   wins either one, not both. Multi-reference (per-viseme/per-region) is the
  4. obvious next step — NOT implemented here.

## Verdict

Technique works for detail (800² photographic quality from 512² neural
cost at inference) but is NOT realtime-sequential as built (22.9 vs 11.25
ms). Realtime requires the pipelined architecture (measured headroom exists:
22.9 < 40 ms) plus mask/detect optimization (half-res masks, VIDEO tracking
mode — both measured next steps, neither implemented). No conversational
integration until the seam and the pipeline are resolved.
