# fast-float streaming — measured findings

Date: 2026-12-05. Isolated `float-eval/ff/` env (py3.10, torch 2.7.1/cu126,
eager `optimization_mode="none"`). Upstream `fast-float/` code read-only.
Weights reused unmodified (float.pth + wav2vec2 + emotion encoder).
No LiveKit/Docker/frontend/TensorRT/compile. License: code MIT, weights
CC BY-NC-ND (research-only, no redistribution, no derivatives).

## The core question, answered

**Genuine incremental motion inference — within a clip — but NOT
incremental audio ingestion.** Read from the code, confirmed by measurement:

- `sampler.sample()` yields 50-frame ODE windows with 10-frame
  autoregressive carryover; the producer thread hands each window to
  decode workers as sampled; the dispatcher submits decoded frames while
  later windows still solve. Motion for window k+1 does not exist when
  window k's frames hit the wire. This is NOT decode-of-a-finished-sequence.
- BUT whole-clip wav2vec encoding precedes all sampling ("encoding audio
  first with whole audio" — their comment), and every chunk ODE restarts
  from fresh noise: their own code notes 3–5x normal-step pose jumps at
  50-frame boundaries, mitigated by seam-blending. Across separate
  requests there is zero carryover.
- Batched-chunk mode ignores the frame dispatcher (their warning).

## Latency (RTX 3080, resident agent, eager, 512² @ 25fps)

| | First request (cold agent) | Resident (same portrait) |
|---|---|---|
| Model load | ~5.8 s (once) | 0 |
| Preprocess (face crop) | ~1.0–1.3 s | ~0.04 s (portrait cache hit) |
| Audio encode (GPU) | 37 ms | 37 ms |
| First 50f ODE window | ~120–190 ms | ~120–190 ms |
| First decode + dispatch | ~20 ms + micro-batch | same |
| **TTFF request → first frame** | **~1.7 s** | **~0.14–0.23 s** |
| Delivery cadence | ~124 fps (5× realtime — buffer-then-play at 25fps works) | same |
| Full 125f wall | ~2.8 s | ~1.3 s |
| VRAM peak | 5.3 GB (7.0 GB on first-ever tune) | ~5.3 GB |
| Gaps / errors | 0 / 0 | 0 / 0 |

Stage timers (`ode_solve 120ms/chunk`, `audio_encode 37ms`) are their
pipeline's own — the ~5x ODE speedup over the reference (1.96 s) is
measured, mechanism plausible (torch 2.7 SDPA + prebuilt CFG + no-grad
throughout), not fully decomposed. Stated as measured-with-uncertainty.

## Behavior tests (same portrait throughout)

- **Parity**: fast-path S2E matches official quality (reviewed
  `compare_official_fast.png`) — identity, motion character, no loss.
- **Voice** (British emma, 116f): works. **Happy**: expressive, preserved.
- **Silence** (125f): holds, calm, one natural blink. No dissolve.
- **A/V sync**: frame counts match audio duration (125/5.0s, 116/4.6s,
  63+62/split); dispatcher pts attached per batch; assembled MP4s play
  clean. No drift measured over 5 s spans.
- **Continuity ACROSS utterances — FAILED**: split 5 s clip into two
  sequential requests on the resident agent: boundary jump 16.2 vs
  normal step 1.8 (**9.1x**). Same-audio control: same-index frames
  differ 1.6 (deterministic given seed — good) but the end→start
  boundary still jumps 14.5. The jolt is the cold restart, not content.
  Every conversational turn boundary would visibly jump as built.

## Verdict

fast-float's streaming is real where it counts (sub-second TTFF on a
resident model, 5x-realtime delivery, quality and emotion and silence
all preserved) and honestly batch-shaped everywhere else (whole audio
upfront, fresh-noise restart per request, documented 50f seams). It
upgrades FLOAT from "8 s to first frame" to "first frame in ~0.2 s,
rest streaming" — the outstanding engineering problem is now bounded:
utterance-boundary continuity, not latency. No optimization, compositing,
or enhancement attempted. Next options (not started): boundary
cross-fade/pose-match, precomputed portrait crop, torch.compile/TensorRT
backends — each needs its own measurement before any claim.
