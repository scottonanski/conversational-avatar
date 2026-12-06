# Conversational Avatar

Kate is a local desktop avatar you can talk to. She animates while listening, preparing a reply, and speaking. You can speak hands-free or type in the transcript panel. With the WebRTC echo-cancelled route active, you can also speak over a reply to interrupt it.

| Component | Live app |
|---|---|
| Conversation | Ollama streams replies from Qwen 2.5 1.5B on the CPU. Kate's system prompt is in [`live/chat.py`](float-eval/live/chat.py). |
| Speech | Faster Whisper transcribes on the CPU. A resident Kokoro server synthesizes the `bf_emma` voice on the CPU. |
| Animation | Resident StatefulFLOAT carries motion between requests on the GPU. The Qt window follows the audio playback clock while presenting speaking frames. |

## Run Kate

From the repository root on a configured Linux workstation, with Ollama running:

```bash
ollama pull qwen2.5:1.5b
./facial-animation/launch-avatar.sh
```

Wait for the app to finish warming up, then speak normally. **Hands-free microphone** is enabled by default. **Test mic** and **Test speaker** check the audio devices. For spoken interruption, check that the audio status reports WebRTC echo cancellation. **Esc** can cancel the current turn from the desktop window.

To try a different local model for a session:

```bash
ollama pull qwen3.5:4b
AVATAR_OLLAMA_MODEL=qwen3.5:4b ./facial-animation/launch-avatar.sh
```

The launcher uses `float-eval/ff`, a local Python environment, and enables Ollama and echo cancellation by default. See the [live app guide](float-eval/LIVE.md) for dependencies and the current workstation-specific setup details.

## Measured on the development workstation

- An RTX 3080 10 GB native Qt fixture run painted **94/94 speaking frames** and submitted all 90,000 audio samples with zero playback underruns. That run used prepared audio and measured Qt paint events.
- On the i7-10700K, six streamed turns with Kate's prompt took a median **0.58 s** to first text chunk ready for synthesis with Qwen 2.5 1.5B and **3.74 s** with Qwen3.5 4B. Both ran CPU-only, with thinking disabled. The measurements stop before synthesis, facial rendering, and playback.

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
  FF.md                    fast-float streaming findings (~0.2 s resident TTFF, no incremental audio ingest)
  STATE.md                 persistent motion state (9.1x handoff jolt -> 2.6x)
  LIVE.md                  interactive application + lifecycle/reliability findings
  live/                    the application (chat.py, visual.py, audio.py, app.py)
  upstream             -> submodule: deepbrainai-research/float (ICCV 2025)
  fast-float           -> submodule: mohamed-em2m/fast-float (streaming server)
```

## Licenses

- Original code and experiment records in this repo: MIT (see LICENSE).
- `soulx-flashhead/src_audio_cpp` (audio.cpp), FLOAT, fast-float: their own
  licenses apply (MIT/Apache-2.0 for code — see each tree).
- Model weights are NOT included. FLOAT checkpoints: CC BY-NC-ND 4.0
  (research-only). Kokoro-82M: Apache-2.0. LTX VAE (FlashHead Lite):
  OpenRAIL-M — local eval fine, redistribution restricted.
