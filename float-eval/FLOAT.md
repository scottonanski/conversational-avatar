# FLOAT feasibility evaluation — measured findings

Date: 2026-12-05. Isolated `float-eval/` (uv Python 3.10 + torch 2.0.1/cu118,
official `upstream/` unmodified, weights unmodified). License: CC BY-NC-ND
4.0 — research-only local evaluation, no redistribution, no derivatives.

## Headline: visually convincing, conversationally too slow as built

FLOAT renders a coherent, photorealistic talking woman from our portrait:
identity preserved across all runs, varied speech-tracked mouth shapes,
no compositing seams (single generative model), no photographic tricks.
Human review of strips + videos carries this; proxy metrics are not cited
for quality anywhere below.

## Latency (RTX 3080, 125f @ 25fps, nfe=10, euler)

Content-independent across speech / British-female voice / silence / happy:

| Stage | Cold | Warm (same process) |
|---|---|---|
| Model load | 5.3–6.0 s | 4.5–4.8 s |
| Preprocess (face crop + wav2vec) | 1.3 s | 0.04 s |
| ODE inference | 3.5 s (**~36 fps**) | 2.0 s (**~64 fps**) |
| Save + mux | 1.1–1.2 s | 1.1–1.2 s |
| **TTFF (process start → playable MP4)** | **~13 s** | **~8 s** |
| Steady-state floor (resident model) | — | **~3.2 s** per 5 s utterance |
| VRAM peak | 5.0–5.2 GB | 5.0–5.2 GB |
| RSS | 3.7 GB | 4.6 GB |

The required distinction, measured: throughput is 36–64 fps ("faster than
realtime") yet she cannot begin speaking for ~8 s warm / ~13 s cold,
because the whole clip generates before the first frame exists. No
incremental streaming in this implementation — encode-then-decode per clip
(author confirms: streaming API is future work). VRAM ~5 GB fits the
10 GB card with headroom.

## Behavior tests (same portrait, same 5 s speech unless noted)

- **Parity** (`float_speech_s2e.mp4`): talking, lip-tracked, identity held.
- **British female voice** (`float_voice_emma.mp4`, 116f): works, incl. a
  natural mid-utterance blink. Voice is just audio — as expected.
- **Silence** (`float_silence.mp4`): **holds** — calm closed-lip frames,
  identity intact, no FlashHead-style dissolve/smear. The model has a
  usable idle prior. It does not fidget or "listen" actively; stillness,
  not presence — but stillness is composable, smear is not.
- **Emotion** (`float_speech_happy.mp4` vs S2E): explicit `happy` is visibly
  more expressive (smiles, teeth, open vowels). Native control confirmed
  working; S2E default is comparatively neutral. Intensity scale
  (`e_cfg_scale` 5–10) and other labels untested.

## Gaps (recorded, not claimed)

- No streaming: batch-only, TTFF is the floor. fast-float's streaming
  server is the candidate IF this baseline is worth streaming — not built.
- `no_crop` path untested (auto-crop adds edge padding on our portrait).
- Only nfe=10/euler defaults; no quality/speed tradeoff sweep.
- 512² native only; there is no 768 FLOAT. FlashHead 768 remains the
  resolution reference — FLOAT 512 vs FlashHead 512 visual A/B not yet done.
- Framing differs from FlashHead (tighter crop) — same-index comparison
  would need alignment, noted for the future A/B.

## Verdict

FLOAT passes the acceptance criterion the hybrid failed: convincing
photorealistic human, native emotion control, natural silence behavior.
It fails conversational latency as built (~8 s warm TTFF vs the need to
begin speaking in well under a second). The open question is now purely
architectural: stream the first frames early (fast-float path, complexity
cost) or accept multi-second turn-taking (not conversation). No
optimization, compositing, or enhancement attempted per instructions.
