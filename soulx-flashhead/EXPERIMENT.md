# SoulX-FlashHead Lite — feasibility experiment (isolated proof of concept)

Prototype in `../facial-animation/` untouched (md5-verified portrait copy only).
All work inside `soulx-flashhead/`. No Docker, no system Python changes, no build
needed (prebuilt binary), no unrelated installs. No processes disturbed (read-only polling).

## Setup (measured)

- Prebuilt `audio-v0.9.7-bin-ubuntu-x64-vulkan-portable.tar.gz` (84 MB, 1.9 s download,
  sha256 `31b238ae…75eb` MATCHES published value). No CUDA toolkit on box and none installed.
- Vulkan backend sees RTX 3080 directly (`nvidia_icd.json` present). CUDA backend
  not attempted (no nvcc; would need a 4 GB toolkit for uncertain gain).
- Model: `SoulX-FlashHead-Lite-Q8_0.gguf`, 2.7 GB on disk. Kokoro-82M Q8 for test speech.
- Test voice: Kokoro `af_heart`, CPU synthesis, 2.2 s for 4.55 s of speech (seed 7).
- GPU baseline at test time: 2736 MiB used / 7470 MiB free (shared box).

## Licenses (checked, not assumed)

- GGUF packaging (audio-cpp): Apache-2.0. DiT weights: Apache-2.0. wav2vec2: Apache-2.0.
- **LTX VAE (used by Lite): OpenRAIL-M.** Local eval is fine; redistribution must
  preserve the RAIL-M license and cannot be relicensed Apache-2.0. Pro (Wan VAE) would
  be fully Apache-2.0 but is not tested here and no Pro weights were downloaded.

## Headline result 1: 512×512 does NOT fit (stopped, evidence kept)

Default 512² streaming allocation requests one 8.9 GB VAE graph buffer → `OutOfDeviceMemory`
in 3.8 s, VRAM touched 5486 MiB during the failed alloc. Source audit
(`src/models/soulx_flashhead/va​e.cpp`): all VAE graphs are bound into ONE shared
arena at startup; no user-facing size knob exists. With ~7.4 GB free it cannot fit,
period. cuDNN path (5.2 GB on a 5090) needs a CUDA build + headers — not available
without a toolchain install; not attempted per "isolated, no engineering project" constraint.

## Headline result 2: 256×256 works, warm runs FASTER than realtime

| Test (5 s, streaming, 256²) | Wall | Cold TTFF | Warm chunk | Warm RTF | VRAM peak | Out |
|---|---|---|---|---|---|---|
| Speech | 14.5 s | 5.8 s (chunk 0) | 0.56 s / 0.96 s audio | **0.59** | 7090 MiB | `flash256_speech.mp4` (125f, +audio) |
| Silence | 7.2 s | — | — | — | 7164 MiB | `flash256_silence.mp4` (144f, padded block) |
| Speech-silence-speech | 7.7 s | — | — | — | 7331 MiB | `flash256_mixed.mp4` (125f, +audio) |

VRAM peak = baseline + ~4.3–4.6 GB. First run pays model load + graph warmup (chunk 0:
5.8 s); steady state is realtime-capable on a 3080 at 256². (Why speech run was slower
overall than silence/mixed: cold Vulkan pipeline compile on first invocation.)

## Headline result 3: quality split — speech excellent, silence dissolves

- Speech: identity preservation excellent (same woman, hair, makeup, necklace);
  varied mouth shapes track the narration. 256² is soft but the likeness is unmistakable.
- Silence: progressive drift — clean → ghost/double → full facial smear over 5 s,
  monotonic, no recovery while silence persists. The model has no idle prior; without
  audio drive the DiT wanders and error accumulates through chained chunks.
- Mixed: degrades into the silence gap, RECOVERS to clean identity when speech
  resumes. Speech re-anchors it.

## Verdict for the hybrid plan

- Speaking engine: YES, feasible on this hardware at 256² (realtime once warm,
  ~4.5 GB VRAM over baseline — coexists with other loads). 512² is out on 10 GB shared.
- Listening engine: stays photographic. FlashHead must NEVER run on silence —
  gate it behind voice activity. This failure mode is the strongest evidence yet for
  the split: photographic idle + neural speech, switched on audio energy.
- Not integrated (per brief). System RAM delta not isolated-measured (30 GB box, no
  pressure observed) — recorded as a gap, not a claim.

## Reproduce (from `soulx-flashhead/`)

```
./audiocpp_cli --family soulx_flashhead --task gen \
  --model models/SoulX-FlashHead-GGUF/SoulX-FlashHead-Lite-Q8_0.gguf \
  --backend vulkan --threads 8 --audio outputs/speech_5s.wav \
  --request-option reference_image_file=assets_portrait.png \
  --request-option width=256 --request-option height=256 \
  --mode streaming --out-dir outputs/<name> --log --log-file outputs/<name>/run.log
venv/bin/python tools/models/video_artifacts_render.py --input outputs/<name> \
  --audio outputs/speech_5s.wav --output outputs/<name>.mp4
```
Play: `ffplay outputs/flash256_speech.mp4` (same for silence, mixed).

## Resolution ladder (cuDNN, Q8, 4 steps, same portrait+audio, streaming)

| Res | Wall 5 s | Warm/chunk | Warm RTF | Realtime? | VRAM peak | Out |
|---|---|---|---|---|---|---|
| 512 | 10.5 s | 0.69 s | 0.72 | YES | 6323 (+4.9G) | 657 KB |
| 640 | 12.6 s | 1.07 s | 1.12 | NO (+12%) | 7166 (+5.6G) | 1.1 MB |
| 768 | 16.8 s | 1.59 s | 1.66 | NO | ~8.0G est. | 1.8 MB |
| 800 | 17.9 s | 1.77 s | 1.84 | NO | 8466 (+7.0G) | 1.8 MB |

Scales ~linearly in pixels. Realtime line falls between 512 and 640. 800 leaves
~1.5 GB headroom — too tight to share the card. Conclusion: 512 neural for motion
+ photographic compositing for detail is the right split (owner hypothesis confirmed
by measurement). VAE path verified cuDNN on all runs (ggml path cannot fit at any
tested res; identical chunk times across a malformed/repaired exec-plan repeat).

## Voices (Kokoro CPU, same text, seed 7)

`outputs/voice_bf_{emma,isabella,alice,lily}.wav` (4.4–4.8 s, en-gb). CPU synthesis,
GPU untouched. Audio input stays a plain wav — ElevenLabs drop-in ready.

## Photographic-library integration (investigated, NOT implemented)

- Reference selection: supported today — pipeline takes one `reference_image_file`;
  choosing the best library photo per utterance needs no code changes.
- Enhancement/compositing (neural motion + photographic hair/skin/bg): NOT natively
  supported (single reference encoded once into a 33-frame latent; `color_correction_strength`
  blends global stats only, default 1). Would need landmark-aligned custom blending.
- Speaking↔listening handoff: VAD-gated engine switch; photographic holds silence,
  FlashHead takes voiced spans (validated failure mode above makes this mandatory,
  with ~1 s of hysteresis so болезней boundaries don't flap).
