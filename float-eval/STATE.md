# Persistent motion state — measured findings

Date: 2026-12-05. `stateful_float.py` subclasses upstream FLOAT, overriding
only `sample()` with three marked changes (prev_x/prev_wa init from carry,
tail recording, seam-tail carry). Upstream `fast-float/` untouched.

## Mechanism status

Carrying the final 10 motion frames + 10 audio-feature frames + 2-frame
seam tail across requests works with zero latency/VRAM cost (TTFF 0.16 s,
VRAM ~5.7 GB, same as independent). The 10-frame autoregression steers the
new request's first chunk from the previous request's ending instead of
zeros. All state stays on the resident model; nothing is recomputed.

## Boundary results (split 5 s utterance, gapless halves, same process)

| Handoff | Jump / normal step | Ratio |
|---|---|---|
| Independent (cold restart) | 16.16 / 1.78 | **9.1x** (reproduces pre-registered finding) |
| Stateful (carried context) | 4.59 / 1.78 | **2.6x** |
| Stateful + noise-seeded x0 | 7.60 / 1.75 | 4.3x — **worse, rejected** |
| Silence bridge in (utt→sil) | 4.26 / 1.78 | 2.4x |
| Silence bridge out (sil→utt) | 3.78 / 1.57 | 2.4x |

Seeding the solver's initial noise from carried motion hurts (flow-matching
expects N(0,I) start; motion-like start solves worse). Fresh noise +
carried conditioning is the better combination — kept; x0 variant dropped.

## Verdict: improvement, not resolution

9.1x → 2.6x is a 3.5x reduction, but 2.6x a normal step may still read as
a small jolt in motion. `review_boundary.mp4` (top: independent handoff,
bottom: stateful handoff, same halves) is provided for human judgment —
stills cannot settle this; only playback can. No post-render crossfade or
compositing attempted. Next options if 2.6x is judged visible: longer seam
blend window, 1–2 frame cross-dissolve at the handoff (cheap, honest),
or overlapping audio windows with shared context.

## Build-order gotcha (recorded so nobody repeats it)

`DirectionInfer.Q` is registered `persistent=False` → invisible to
`state_dict`. The agent builds weights-first (Q derives from checkpoint);
building converted-first then loading weights leaves a RANDOM motion
basis — my first continuity run measured garbage and its 1.05x "result"
is void. Fixed by `build_stateful()` (weights → convert → move → eval);
fidelity vs stock is 0.0. All numbers above come from the fixed build;
stateful outputs reproduce stock determinism (same-index diff 1.6/255).

## End-to-end position

Resident model: first frame ~0.2 s, 124 fps delivery, ~5.7 GB VRAM,
quality/emotion/silence preserved, handoff jolt reduced 9.1x → 2.6x.
Remaining before an interactive demo: human verdict on `review_boundary.mp4`
(whether 2.6x passes), then Chat(Kokoro TTS + LLM) + Visual + Audio
wiring with end-to-end latency measured — renderer latency alone is no
longer the number that matters.
