# K.A.T.E.

K.A.T.E. is a local photorealistic desktop avatar. Talk into your microphone or type a message:

- **Speech input:** Hands-free Silero VAD with WebRTC echo cancellation and local CPU transcription via Cactus Whistle.
- **Conversation & persistent mind:** Local **Ollama** (including multimodal vision models like `qwen3.5:4b`), Kate's **Unified Merkle-MemeGraph PMM** (model-agnostic persistent mind with async two-speed cognition), **Google Gemini**, **Ollama Cloud**, or any **OpenAI-compatible** endpoint.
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
- **Settings / Mind Inspector:** Switch AI provider (`ollama`, `gemini`, `pmm`, `openai_compat`) and model between turns without restarting (while on PMM, changing models hot-swaps only the transient LLM engine on the same continuous mind). Click **Mind Inspector** in PMM mode to verify cryptographic hashes and inspect Kate's identity lineages, commitments, reflections, and 2nd-order meta-reflections live.
- **Test mic / Test speaker:** Quick audio level and playback checks in the sidebar.
- **Telemetry bar:** Shows live CPU, RAM, VRAM, dropped frames, GUI onset latency, Google GNM webcam status (`GNM: <cue>+cam`, `cam live (no face)`, `off`, `no-venv`, or `no-cam`), and live Merkle-MemeGraph Mind status (`nodes • adopted traits • open commitments • reflections/meta-reflections • tip hash`) in PMM mode.

For voice, animation, vision, and hardware options, edit [config/settings.toml](config/settings.toml) and restart Kate. See the [configuration guide](docs/configuration.md).

## Live Webcam Vision & Google GNM (Optional)

K.A.T.E. can watch your webcam with **Google GNM v4.0** (`GLR_EDGE_XXS`, CPU XNNPACK — **0 MB GPU VRAM**) to:

1. Track 729 facial landmarks and 3D head pose (`smiling`, `surprised`, `concerned`, `nodding`, `shaking head`, `looking away`, `attentive`) to steer Kate's expressions and conversational tone.
2. Attach a fresh resized webcam JPEG (`send_image = true`) to each turn so vision-capable models can actually see you and what you show them.

**Supported vision backends:**
- **Local Ollama** (default `qwen3.5:4b`, or `gemma4:e2b-it-qat`) — Kate checks `/api/show` automatically and skips image attachments cleanly if you switch to a text-only model like `llama3.2:latest`.
- **Persistent Mind Model (`./launch-pmm.sh`)** — Streams turns through Kate's unified Merkle-MemeGraph with live webcam snapshots attached to vision-capable engines (`qwen3.5:4b`, `gemma4:e2b-it-qat`, or `gemini:...`) and records grounded `perception` nodes in the graph without bloating the database with raw images.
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

### Persistent Mind Model (Unified Merkle-MemeGraph PMM)

```bash
./setup.sh --pmm
./launch-pmm.sh
```

[Persistent Mind Model](https://github.com/scottonanski/persistent-mind-model-v1.0) is an artificial machine runtime cognition architecture — not just a chat history store. In K.A.T.E., the language model acts strictly as a swappable **transient engine**, while Kate's **Unified Merkle-MemeGraph** (`pmm/mind/`, persisted in `~/.local/state/kate-pmm/kate_mind.db`) is her **permanent mind**:

- **Ledger and MemeGraph in one verifiable SQLite DAG:** Every node (`user_turn`, `perception`, `assistant_turn`, `concept`, `reflection`, `meta_reflection`, `commitment_*`, `identity_*`) has its own deterministic SHA-256 hash covering its payload, every typed causal parent edge (`replies_to`, `perceived_during`, `reflects_on`, `reinterprets`, `commits_to`, `adopts_identity`, `tagged_concept`), and a linear `prev_hash` spine. Indexed `state_heads` serve Kate's Present Mind Card in under a millisecond without rebuilding the graph per turn.
- **Asynchronous two-speed cognition:**
  - **System 1 (Fast Present Voice):** Streams natural spoken replies sentence-by-sentence using only a compact Present Mind Card (adopted identity traits, open self-commitments, recent reflections/meta-reflections, and 2-hop graph associations) plus live webcam/GNM perception.
  - **System 2 (Async Recursive Cognition):** Runs in the background while idle (yielding the GPU during live speech) to extract real semantic concepts, write 1st-order reflections, manage self-commitments, run automatic **2nd-order meta-reflections** every 3 reflections (reasoning about *why* she has been reasoning that way), and govern multi-turn identity adoption (`identity_proposal` → `identity_anchor` → strictly later-turn `identity_ratify` → `identity_adoption` with `O(depth)` cryptographic lineage verification).
- **Model-agnostic engine hot-swapping:** Change `[pmm].model` in **Settings** (e.g., `qwen3.5:4b`, `gemma4:e2b-it-qat`, `llama3.2:latest`, or `gemini:gemini-flash-latest`) to swap the reasoning engine live without breaking Kate's continuous mind.
- **Live Mind Inspector & CLI:** Click **Mind Inspector** in the sidebar (or run `.venv/bin/python -m pmm.mind.inspect`) to verify graph hashes and view Kate's active identity lineages, commitments, reflections, and concepts. To import turns non-destructively from an older `experiment.db`, run `.venv/bin/python -m pmm.mind.inspect --import-legacy ~/.local/state/kate-pmm/experiment.db`. Set `KATE_PMM_LEGACY=1` to use the legacy `oneshot_cli` path.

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
.venv/bin/python -m pmm.mind.inspect               # Verify Merkle-MemeGraph hashes & inspect Kate's Mind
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
