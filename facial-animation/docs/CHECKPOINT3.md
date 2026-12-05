# Checkpoint 3 — Continuous deformation + adaptive transitions (measured)

No RIFE/torch/new deps. A/B/C preserved. D is the corrected-preview candidate.

## 1. Mesh audit (root causes found and fixed)

Forward per-triangle compositing had three confirmed defects:
1. Hard 1/0 triangle masks + int32 rounding → 1px gaps/overlaps at shared edges.
2. Rejected slivers falling back to unwarped source pixels while neighbors warped
   → patchwork borders (owner's suspicion confirmed).
3. Feathered face-hull mask cutting through deforming skin → jaw seam (seen in tests).

Fix (`app/morph_continuous.py`): single Delaunay of the intermediate shape, dense
backward sampling maps, ONE `cv2.remap` per source. Border pinned static so the
triangulation covers the full frame — no mask, no hull edge on skin, no seams possible.
Degenerate slivers keep the continuous affine fallback (no patchwork).
Identity tests: forward impl max diff 1 LSB (0.08% px); backward impl bit-perfect (0, 0.00%).

## 2. Metric honesty: both automatic metrics are gameable

- Laplacian sharpness: polygon edges inflate it (C scored +5% while looking worse).
- Flicker ratio: crossfade wins ALL 21 bridges (0.40–0.80x natural) because blur
  suppresses temporal diffs — it rewards ghosting. Morph 0.61–1.39x, flow 0.74–2.05x.
Neither metric is used alone anymore. Selection gate is human-anchored on 5-way
strips (A/xfade/aligned/flow/morph/B): compatible endpoints (landmark RMS <9px at
960²) → crossfade (smooth, no ghost when aligned); larger jumps → continuous morph
(single face, no doubling). Result: 8 crossfade + 13 morph. Flow documented equivalent
alternative (clean on both test bridges). DIS + affine use OpenCV built-ins only.

## 3. Problem-bridge findings (owner timestamps)

- 1.96s = bridge0 (714→6, compat): all methods clean; D uses morph, fine either way.
- 19.38s = bridge13 (164→9, harder): B ghosts (hair/face doubling), C blocks
  (eye/nose patches), D continuous single face — D wins visibly. See
  `stack_bridge13_BCD.jpg`, `methods_5way_bridge0_13.jpg`, `vs_bridge13_BCD_h264.mp4`.
- 28.42s = ORIGINAL FOOTAGE (seg20 [364-412], source f367), not a transition.
  Source frames 365–369 show lips parting/teeth/pursing (`p3_source_footage.jpg`).
  Two honest conclusions: (a) no transition method can fix this — it is inherited
  motion; (b) listening-v2 still leaks: the (364,51) run contains mouth-active
  frames. Expressive gate (smile>0.5, vel<0.03, ap<0.12) needs tightening
  (propose vel<0.02, ap<0.08 + per-frame audit). Real fix is the planned
  silent-listening capture, which removes the pool-size pressure entirely.

## 4. Deliverables (all 720f / 30.00s / 960² / 24fps unless noted)

- D: `preview_D_adaptive_h264.mp4` (20 MB) — same order as B/C, adaptive 8/13 bridges.
- `adaptive.json`: per-bridge jump, all four flicker ratios, winners, 10 unique / 21
  joins (repetition disclosed), rejections: none >3x (threshold kept, gate decides).
- Costs: flow 2.6s + morph 27.6s precompute (0.21s/frame offline); playback =
  JPG decode only (~2.8ms, budget 41.7ms). Viewer unchanged, plays graph order.

## 5. Remaining artifacts (not concealed)

- Only 10 unique joins in 21 (short-cycle repetition from a ~10–15s strict pool).
- v2 expressive leak (seg [364-412] mouth activity) — audible as silent mouthing risk.
- Morph mids softer than endpoints (68–79 vs 250–279 Laplacian — double-resample
  blur, no ghosting). Prefer honest softness over sharp artifacts; numbers attached.
- 70% human rating still uncollected — needs owner blind protocol with unique-vs-
  repeated split (10 unique pairs rated separately from repeats).
