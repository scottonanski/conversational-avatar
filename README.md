# Conversational Avatar — photorealistic, real-time, on one RTX 3080

A photographic motion library, two evaluated neural talking-head engines,
and a working audiovisual conversational application with persistent
facial motion state — built measurement-first over ~14 hours
(DON'T GUESS. MEASURE.).

## What this is

Three independent systems coordinated through a thin application —
Chat, Visual, Audio. No memory systems, no cognitive layers:

| System | Implementation | Status |
|---|---|---|
| Chat | Interchangeable LLM (`CHAT_BACKEND=echo` default, `openai_compat` via env) | Working |
| Visual | Resident FLOAT Fast + persistent cross-request motion state | Working, preferred engine |
| Audio | Mic in (sounddevice), faster-whisper STT, Kokoro TTS (audio.cpp GGUF, `bf_emma`), clocked A/V playback | Working |

End-to-end: typed or spoken input → reply → her voice → her face moving,
first speaking frame ~0.2–0.6 s after audio is ready, state never reset.
Full loop ~3 s (dominated by per-utterance TTS load — the known next cut).

## Repository map

```
facial-animation/          photographic listening library + viewers
  app/                     viewer.py, interactive.py, morph_continuous.py, converse.py
  tools/                   offline preprocessing (extract/landmarks/segments/graph)
  library/                 clips.json, graph.json, metrics.csv, landmarks (frames excluded: reproducible)
  docs/                    PLAN.md, CHECKPOINT1-4.md, INTERACTIVE.md
soulx-flashhead/           FlashHead ladder (cuDNN GGUF build) + hybrid experiment
  EXPERIMENT.md            256/512/640/768/800 benchmarks, silence-dissolve finding
  hybrid/                  HYBRID.md (FAILED: compositing seams), composite script + evidence
float-eval/                FLOAT + fast-float evaluation + live application  <-- start here
  EVAL.md                  implementation selection rationale
  FLOAT.md                 official FLOAT findings (13 s cold TTFF, silence holds, emotion works)
  FF.md                    fast-flat streaming findings (~0.2 s resident TTFF, no incremental audio ingest)
  STATE.md                 persistent motion state (9.1x handoff jolt -> 2.6x)
  LIVE.md                  interactive application + lifecycle/reliability findings
  live/                    the application (chat.py, visual.py, audio.py, app.py)
  float-eval/upstream  -> submodule: deepbrainai-research/float (ICCV 2025)
  fast-float           -> submodule: mohamed-em2m/fast-float (streaming server)
```

## Headline measurements (RTX 3080 10 GB, all recorded, none asserted)

- FLOAT inference throughput 36–64 fps, but batch TTFF ~8–13 s — throughput is not latency.
- fast-float streams first frame in **~0.14–0.23 s** on a resident model; 124 fps delivery; ~5.3 GB VRAM.
- Persistent motion state cuts utterance-boundary jumps **9.1x → 2.6x** of a normal frame step (independently verified at 7x by a second method).
- Failed branch preserved honestly: 512-neural + photographic compositing won sharpness (404–450 vs 81–133) but failed human review (mouth seams) — `hybrid/HYBRID.md` records the FAILED verdict.
- Lifecycle: single residency recovered ~2 GB VRAM (6.8 → 4.8 GB); paced listening burns ~9% GPU vs 81% unpaced; orderly shutdown verified across close-during-listen/render/play.

## Reproduce

Weights are NOT in this repo (FLOAT checkpoints are CC BY-NC-ND: research-only, no redistribution):

```bash
git clone --recurse-submodules https://github.com/scottonanski/conversational-avatar.git
cd conversational-avatar/float-eval
uv python install 3.10 && uv venv --python 3.10 venv   # official FLOAT (torch 2.0.1/cu118)
uv venv --python 3.10 ff                               # fast-float path (torch 2.7.1/cu126)
# checkpoints: float.pth (827 MB, HF mirror yuvraj108c/float),
#   facebook/wav2vec2-base-960h, r-f/wav2vec-english-speech-emotion-recognition
./ff/bin/python ff_test.py --all        # streaming battery
./ff/bin/python live/app.py             # the application (echo backend default)
```

Kokoro TTS runs via the audio.cpp GGUF build (see `soulx-flashhead/EXPERIMENT.md`);
STT via `pip install faster-whisper`; open `CHAT_BACKEND=openai_compat` with
`LLM_BASE_URL`/`LLM_MODEL` for a real language model.

## Licenses

- Original code and experiment records in this repo: MIT (see LICENSE).
- `soulx-flashhead/src_audio_cpp` (audio.cpp), FLOAT, fast-float: their own
  licenses apply (MIT/Apache-2.0 for code — see each tree).
- Model weights are NOT included. FLOAT checkpoints: CC BY-NC-ND 4.0
  (research-only). Kokoro-82M: Apache-2.0. LTX VAE (FlashHead Lite):
  OpenRAIL-M — local eval fine, redistribution restricted.
