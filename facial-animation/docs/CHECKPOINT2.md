# Checkpoint 2 — Compatibility graph + geometric morphing (measured)

No RIFE/torch. No new dependencies (OpenCV + scipy only). Originals untouched.

## 1. Listening v2 (temporal, not single-threshold)

Geometric mouth aperture (lip landmarks 13–14 / eye distance 33–263) + ±3f range + velocity,
combined with blendshapes. Three classes: relaxed / expressive (smile>0.5, low velocity,
aperture<0.12) / speech. Result across 1107 motion frames: relaxed 408, expressive 112,
speech 587. Old classifier called 628/722 primary frames silent (too loose — confirmed
owner's speech-like observation); strict geometric core is 247f/10.3s primary (+118f gemini,
+43f vaxNU). Pool is small because the criterion is honest.

## 2. Motion graph (`tools/05_graph.py`, `library/graph.json`)

Score (lower=better): 0.40 landmark-RMS + 0.25 mouth/eye config + 0.15 head-center/scale +
0.10 expression + 0.10 velocity-mismatch. Endpoints adjustable ±12f. 21 transitions,
scores 0.018–0.123, mean 0.051. 4 flagged hard (>0.09) — disclosed, not hidden.
Supplementary sources admitted as candidates but never selected (scores uncompetitive) —
excluded honestly per "must earn inclusion." Viewer now plays graph order when present.

## 3. Geometric morphing (`tools/06_morph.py`)

Delaunay mesh warp inside feathered face-hull mask + crossfade outside (hair/bg untouched).
Degenerate/extreme triangles rejected (area<25px², affine det outside 0.25–4 fall back to
source pixels). Precompute 82ms/frame offline (10.4s for 21×6f); runtime playback is plain
JPG decode (~2.8ms) — realtime unaffected. Hardest pair (0.123) shows foldover blocks:
morph cannot rescue bad endpoints — compatibility-first confirmed necessary.

## 4. Three-way comparison (`tools/07_compare.py`, same order/endpoints for B/C)

- A (legacy): `preview_idle_30s_h264.mp4` — old shuffle + crossfade (kept as reference).
- B: `preview_B_compat_xfade_h264.mp4` — compat order + crossfade 6f (0.16s precompute).
- C: `preview_C_compat_morph_h264.mp4` — compat order + morph 6f (10.4s precompute).
- All 720f / 30.00s / 960² / 24fps. B and C share identical segment order; only bridges differ.
- Mid-bridge Laplacian sharpness over 21 bridges: morph wins 17/21, mean 128 vs 122 (+5%).
  Numbers are indicators only — dense bridge strips (frames 41–48) show both clean on
  compatible endpoints, morph marginally sharper, neither doubled.
- Costs: xfade 0.16ms/frame realtime; morph 82ms/frame offline, 0ms realtime (precomputed).

## 5. Limitations (honest)

- Strict pool ~10s primary → 30s needs ~3x repetition; order is choppier than ideal
  (segments 10–45f). Larger silent capture is the real fix, not heavier interpolation.
- 4 hard joins remain flagged; re-routing or wider windows needed if owner rejects them.
- Morph helps compatible pairs modestly; it does not fix bad endpoints or add new motion.
- 70%-natural rating not yet collected — needs owner blind review protocol (sample size TBD).

## 6. Recommendation

C (compat + morph) as the new clean-preview default: same photographic look, measurably
sharper bridges, zero realtime cost. Next step only after owner watches B vs C: either
widen endpoint search / prune hard joins further, or — with side-by-side evidence —
request RIFE for the 4 flagged joins only.
