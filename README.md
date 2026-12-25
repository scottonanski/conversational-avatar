# K.A.T.E.

K.A.T.E. is a local photorealistic desktop avatar. Talk into your microphone or type a message:

- **Speech input:** Hands-free Silero VAD with WebRTC echo cancellation and local CPU transcription via Cactus Whistle.
- **Conversation & vision:** Local **Ollama** (including multimodal vision models like `qwen3.5:4b`), the vendored **Persistent Mind Model (PMM)** runtime, **Google Gemini**, **Ollama Cloud**, or any **OpenAI-compatible** endpoint.
- **Live facial tracking & webcam eyes (optional):** A CPU-only **Google GNM v4.0** sidecar (`0 MB` GPU VRAM) tracks 729 facial landmarks and 3D head pose and supplies live webcam snapshots to vision-capable models.
- **Voice & animation:** Local **Kokoro** text-to-speech (`bf_lily`) paired with **StatefulFLOAT** (FP16 AMP, reply-tone + GNM emotion conditioning, and a cached breathing idle loop that keeps idle GPU usage near zero).

![The K.A.T.E. desktop window](docs/kate-desktop.png)

## Install

Requirements: Ubuntu 24.04 or 26.04 LTS on x86-64, an AVX2-capable CPU, a working NVIDIA GPU driver compatible with CUDA 12.6 (10 GB VRAM recommended for local GPU Ollama + StatefulFLOAT together), an active PipeWire/PulseAudio desktop session, and at least 20 GiB of free disk space.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download/linux), start Ollama, and install the system packages listed in the [installation guide](docs/installation.md). Then clone and run setup:

```bash
git clone https://github.com/scottonanski/conversational-avatar.git
cd conversational-avatar
./setup.sh
```

Setup creates Kate's Python 3.10 environment (`.venv`), initializes the pinned Fast-FLOAT submodule, downloads and verifies speech and animation assets (~3.0 GB), and offers to pull the configured Ollama model if it is missing. Rerun `./setup.sh` anytime to verify or repair an installation.

## Run

```bash
./launch-avatar.sh
```

Wait until the status line reads **`state: listening`**, then talk naturally or type in the input box and press **Enter** (or click **Send**).

### Controls & Status Bar

- **Speak hands-free:** Enabled by default (`Hands-free microphone`). With WebRTC echo cancellation active, speaking while Kate talks interrupts her naturally.
- **`P`:** Switch to clean full-screen portrait mode (hides the chat sidebar).
- **`ESC`:** Exit full-screen mode, or cancel an in-progress turn.
- **Settings:** Switch AI provider (`ollama`, `gemini`, `pmm`, `openai_compat`) and model between turns without restarting.
- **Test mic / Test speaker:** Quick audio level and playback checks in the sidebar.
- **Telemetry bar:** Shows live CPU, RAM, VRAM, dropped frames, GUI onset latency, and Google GNM webcam status (`GNM: <cue>+cam`, `cam live (no face)`, `off`, `no-venv`, or `no-cam`).

For voice, animation, vision, and hardware options, edit [config/settings.toml](config/settings.toml) and restart Kate. See the [configuration guide](docs/configuration.md).

## Live Webcam Vision & Google GNM (Optional)

K.A.T.E. can watch your webcam with **Google GNM v4.0** (`GLR_EDGE_XXS`, CPU XNNPACK — **0 MB GPU VRAM**) to:

1. Track 729 facial landmarks and 3D head pose (`smiling`, `surprised`, `concerned`, `nodding`, `shaking head`, `looking away`, `attentive`) to steer Kate's expressions and conversational tone.
2. Attach a fresh resized webcam JPEG (`send_image = true`) to each turn so vision-capable models can actually see you and what you show them.

**Supported vision backends:**
- **Local Ollama** (default `qwen3.5:4b`, or `gemma4:e2b-it-qat`) — Kate checks `/api/show` automatically and skips image attachments cleanly if you switch to a text-only model like `llama3.2:latest`.
- **Persistent Mind Model (`./launch-pmm.sh`)** — Attaches the live snapshot transiently to vision-capable Ollama models (default `qwen3.5:4b`) without storing images in the persistent SQLite ledger.
- **Google Gemini** — Sends the live JPEG via `inlineData` alongside your turn.

Because `google-gnm` requires Python 3.12+ while K.A.T.E.'s main environment uses Python 3.10, the GNM tracker runs as an isolated subprocess. If `[vision].gnm_python` is not installed (or `[vision].enabled = false`), K.A.T.E. still runs normally with `GNM: no-venv` or `GNM: off`.

To set up the optional Google GNM sidecar environment inside the repository:

```bash
uv venv --python 3.12 .venv-gnm
uv pip install --python .venv-gnm/bin/python \
  "google-gnm[predict] @ git+https://github.com/google/GNM.git" \
  opencv-python
```

`config/settings.toml` already defaults to `gnm_python = ".venv-gnm/bin/python"` (resolved relative to the repository root, or overridable via `KATE_GNM_PYTHON`):

```toml
[vision]
enabled = true
send_image = true
camera_index = 0
gnm_python = ".venv-gnm/bin/python"
fps = 6
```

## AI Providers

### Local Ollama (default)

Configured in `[ollama]` in [config/settings.toml](config/settings.toml). The default uses `qwen3.5:4b` with full GPU offload (`gpu_layers = -1`, `context_size = 2048`), which fits alongside FP16 StatefulFLOAT on a 10 GB GPU. Pull another local model with `ollama pull <model>` and select it in **Settings**.

### Persistent Mind Model (PMM)

```bash
./setup.sh --pmm
./launch-pmm.sh
```

[Persistent Mind Model](https://github.com/scottonanski/persistent-mind-model-v1.0) is a vendored cognitive runtime that maintains a persistent SQLite event ledger (`~/.local/state/kate-pmm/experiment.db`) tracking context, identity, experiences, and commitments across sessions. Kate sends your message (plus any live webcam snapshot/GNM cue when using a vision model like `qwen3.5:4b`) to PMM and speaks only the visible dialogue field in short segments. **PMM recorded** confirms the turn was committed to the ledger independently of audio playback.

### Google Gemini

Put `GEMINI_API_KEY=your_key` in the Git-ignored `.env` next to the launcher, set `[conversation] backend = "gemini"` in [config/settings.toml](config/settings.toml) (or choose **Gemini** in **Settings**), and launch `./launch-avatar.sh`. Conversation text (and webcam snapshots when `[vision].send_image = true`) are sent to Google; speech recognition, TTS, GNM tracking, and portrait animation stay local.

### One Session with Ollama Cloud

Save your [Ollama API key](https://ollama.com/settings/keys) as `OLLAMA_API_KEY=your_key` in `.env` and pass a hosted model name for a single run:

```bash
./launch-avatar.sh --ollama-cloud gpt-oss:120b
```

Normal `./launch-avatar.sh` runs continue using the backend in `config/settings.toml`.

### OpenAI-Compatible Endpoint

Configure `url` and `model` under `[openai_compat]` in [config/settings.toml](config/settings.toml) (or in **Settings**), and optionally add `LLM_API_KEY=your_key` to `.env`.

## Diagnostics & Tests

```bash
./launch-avatar.sh --selftest                      # Quick chat, CPU, and RAM check (no GPU models)
./launch-avatar.sh --check-mic                     # List audio devices and measure 1 s mic level
./launch-avatar.sh --scripted-turn "Hello Kate"    # Headless E2E render -> runs_live/scripted_turn.mp4
.venv/bin/python -m scripts.doctor                 # Verify assets, CUDA, audio.cpp, and Ollama model
.venv/bin/python -m unittest discover -s tests     # Run unit and release test suites
```

## Documentation

- [Installation guide](docs/installation.md)
- [Configuration reference](docs/configuration.md)
- [Architecture overview](docs/architecture.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Release verification](docs/release-verification.md)
- [Research archive](docs/research-index.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
