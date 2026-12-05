# FLOAT feasibility evaluation — protocol (written before install)

Date: 2026-12-05. Isolated dir `float-eval/`. Nothing outside this dir is
modified. FlashHead install, benchmarks, photographic library and failed
hybrid are preserved (verified present at start).

## Implementation selection (measured against requirements)

| | deepbrainai-research/float (official) | mohamed-em2m/fast-float | localai-org/talking-portrait.cpp |
|---|---|---|---|
| Runtime | PyTorch 2.0.1 cu118, py3.8–3.11 | PyTorch 2.7.1 cu126 + ONNX/TensorRT/NVENC | C++/GGML+CUDA, GGUF |
| Mode | Offline batch `generate.py` | Streaming server (WS/WebRTC/LiveKit) | Batch `tp-cli` per clip |
| Emotion | Native: 7 labels + S2E + `e_cfg_scale` | Same (upstream) | Caller one-hot only |
| License (code) | CC BY-NC-ND 4.0 | MIT (weights still upstream CC BY-NC-ND) | MIT (weights CC BY-NC, no redist) |
| Install weight | torch cu118 + reqs, no Docker/Node | uv + pnpm/Node + Docker/LiveKit + TRT | CMake+CUDA build, needs GGUFs from author's harness (absent here) |
| Streaming | No (whole-clip encode→decode) | Yes (frames while generating) | No ("requires future streaming API" — README) |

Decision: **official PyTorch first.** Reasons: (1) it is the parity
reference every port must match — visual/emotion/silence answers from
anything else are meaningless without it; (2) weights used unmodified,
cleanest under CC BY-NC-ND (research-only local eval, no redistribution,
no derivatives); (3) smallest install satisfying the test battery
(no Docker, no Node, no harness files we don't possess). Its batch nature
directly tests the conversational-latency question: time-to-first-frame
equals full-generation time, and that number is the verdict input.
fast-float's streaming becomes relevant ONLY if the official baseline is
worth streaming. talking-portrait.cpp needs GGUFs we cannot produce
without weight conversion (a derivative under ND) — excluded for now.

Environment: `uv` provides Python 3.10 user-locally (torch 2.0.1 ships
cp310 cu118 wheels; system python3.14 is incompatible). CUDA ships inside
the torch wheels; driver 595.99 is forward-compatible. No sudo, no
system-wide changes.

## Test battery (all with md5-verified `assets_portrait.png`)

1. **Parity**: portrait + `speech_5s.wav` (same inputs as FlashHead ladder).
2. **Voice**: portrait + `voice_bf_emma.wav` (British female, Kokoro CPU).
3. **Silence**: portrait + `silence_5s.wav` — does it dissolve like FlashHead?
4. **Emotion**: same as (1) with `--emo happy` vs default S2E.
5. Measure every run: cold start, warm inference, time-to-first-playable-frame,
   sustained FPS, RAM, VRAM. Playable MP4s for human review before any tuning.

Acceptance: convincing photorealistic human (human eyes decide).
Performance numbers establish feasibility, never quality. No compositing,
no sharpening, no interpolation, no enhancement models.
