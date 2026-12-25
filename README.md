# K.A.T.E.

**Talk face-to-face with a private AI companion right on your own computer.**

K.A.T.E. looks and feels like a live video call. Speak naturally into your microphone—or type in the chat panel—and she listens, responds in her own voice with natural facial expressions, and remembers who she is across conversations. Everything runs locally on your PC by default, with optional cloud models if you prefer.

![The K.A.T.E. desktop window](docs/kate-desktop.png)

## What K.A.T.E. Can Do

- **Hands-free voice conversation:** Just talk out loud. Built-in echo cancellation lets you interrupt her naturally while she is speaking—no push-to-talk button required.
- **Natural face and expressions:** Kate listens attentively with natural breathing, blinking, and subtle posture shifts (no stiff repeating reverse loops), responds quickly using streaming playback, and transitions smoothly between warm, curious, and empathetic expressions.
- **Optional webcam awareness & 60 fps self-view:** If you have a webcam, Kate can see you and notice visual cues (like a smile, nod, or concerned look) while showing a small mirrored preview of your camera in the bottom-right corner—clear of her face. If a webcam freezes or disconnects, K.A.T.E. automatically detects the stall and clears stale snapshots so she never reacts to an old image.
- **Your choice of AI brain:** Runs completely offline with **Ollama** (`qwen3.5:4b` by default), or with **Persistent Mind Mode** (a verifiable long-term mind that reflects and builds continuity over time). You can also switch to **Google Gemini**, **Ollama Cloud**, or any **OpenAI-compatible** service right inside **Settings**.
- **Clean dark studio interface:** Edge-to-edge video canvas, structured conversation feed, quick toggles for hands-free mic and webcam preview, and a one-key distraction-free fullscreen mode.

---

## Before You Install

K.A.T.E. currently runs on desktop Linux:

- **Operating system:** Ubuntu 24.04 or 26.04 LTS (64-bit x86-64) with PipeWire/PulseAudio sound.
- **Graphics card:** An NVIDIA GPU with CUDA 12.6 drivers (10 GB VRAM recommended to run local AI + live face animation comfortably together, e.g. RTX 3080 or newer).
- **Disk space:** At least 20 GB free.
- **Hardware:** A microphone and speakers (or headset). A webcam is optional.

---

## Quick Start (3 Steps)

### 1. Install the two prerequisites

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (manages Python automatically) and [Ollama](https://ollama.com/download/linux) (runs local AI models), then install the Ubuntu system libraries listed in the [installation guide](docs/installation.md). Make sure Ollama is running.

### 2. Download and set up K.A.T.E.

```bash
git clone https://github.com/scottonanski/conversational-avatar.git
cd conversational-avatar
./setup.sh
```

Setup creates an isolated Python environment, downloads and verifies Kate's voice and animation models (~3 GB), and offers to download the default local AI model (`qwen3.5:4b`). You can rerun `./setup.sh` anytime to check or repair your installation.

### 3. Start talking

```bash
./launch-avatar.sh
```

Wait a few seconds until the status dot at the top-right turns green and says **Listening**, then just say hello—or type in the message box and press **Enter**.

> **Want Kate's persistent long-term mind?** Run `./setup.sh --pmm` once, then start her with `./launch-pmm.sh` instead.

---

## Using the Window

- **Speak anytime:** **Hands-free mic** is on by default. Speak naturally; interrupting Kate while she talks stops her mid-sentence and lets you take the floor.
- **Show or hide your camera preview:** Toggle **Webcam PiP** in the right sidebar anytime.
- **Fullscreen portrait (`P`):** Press **`P`** to hide the sidebar and view Kate full screen.
- **Exit fullscreen or cancel (`ESC`):** Press **`ESC`** to leave fullscreen, or press **`ESC`** while Kate is thinking or speaking to cancel the current turn.
- **Switch AI models (`Settings`):** Click **Settings** in the top-right header to switch between **Ollama**, **PMM**, **Google Gemini**, or an **OpenAI-compatible** endpoint between turns—no restart needed.
- **Check Kate's mind (`Mind`):** When running in Persistent Mind Mode (`./launch-pmm.sh`), click **Mind** in the top-right header to inspect her verified memories, reflections, commitments, and emerging identity traits live.
- **Audio check:** Click **Test mic** or **Test speaker** in the sidebar if you want to confirm your microphone level or speaker playback.
- **Status footer:** The compact monospace strip at the bottom-right shows live CPU, RAM, GPU VRAM, response onset time, webcam tracker state, and (in PMM mode) mind summary.

All voice, animation, webcam, and hardware preferences live in [config/settings.toml](config/settings.toml) (restart K.A.T.E. after editing it directly). See the [configuration guide](docs/configuration.md) for every option.

---

## Optional Webcam Vision & Privacy

By default, K.A.T.E. works great with or without a webcam. When you enable the optional **Google GNM v4.0** webcam sidecar, two things happen:

1. **Smooth local self-view (up to 60 fps):** Your mirrored webcam preview runs in the bottom-right corner through a small RAM buffer (`/dev/shm`, zero disk writes).
2. **Visual context for Kate:** A lightweight CPU-only facial tracker (`0 MB` GPU VRAM) reads head pose and subtle cues (nodding, smiling, looking away, concerned) while sending a fresh resized snapshot (`send_image = true`) so vision-capable models (`qwen3.5:4b`, `gemma4:e2b-it-qat`, or Gemini) can actually see you and anything you hold up.

**Your privacy controls:**
- Set `send_image = false` under `[vision]` in [config/settings.toml](config/settings.toml) to keep your 60 fps local self-view and local facial tracking while **never** attaching webcam images to AI prompts.
- Set `show_preview = false` (or click the **Webcam PiP** toggle) to hide your corner preview.
- Set `enabled = false` to turn off the webcam completely.
- If a camera freezes or disconnects, K.A.T.E. detects the stall automatically, deletes any old snapshot, and stops using stale frames.

### Setting up the optional webcam tracker

Because Google's `google-gnm` library requires Python 3.12+ (while K.A.T.E.'s main app uses Python 3.10), it lives in its own small `.venv-gnm` folder inside the repo:

```bash
uv venv --python 3.12 .venv-gnm
uv pip install --python .venv-gnm/bin/python \
  "google-gnm[predict] @ git+https://github.com/google/GNM.git" \
  opencv-python
```

If `.venv-gnm` is not installed, K.A.T.E. still runs normally and shows `GNM: no-venv` in the status footer.

```toml
[vision]
enabled = true
send_image = true
show_preview = true
preview_fps = 60
camera_index = 0
gnm_python = ".venv-gnm/bin/python"
fps = 6
```

---

## Choosing an AI Provider

### Local Ollama (Default — Private & Offline)

Runs locally on your GPU using `qwen3.5:4b` (`gpu_layers = -1`, `context_size = 2048`), tuned to fit comfortably alongside Kate's live face animation on a 10 GB GPU. To try another model, download it with `ollama pull <model>` and select it in **Settings**.

### Persistent Mind Mode (`./launch-pmm.sh`)

```bash
./setup.sh --pmm
./launch-pmm.sh
```

In standard chat mode, an AI only remembers the last few messages. In **Persistent Mind Mode**, K.A.T.E. separates the language model (a swappable **engine**) from her **permanent mind**, powered by the [Persistent Mind Model](https://github.com/scottonanski/persistent-mind-model-v1.0) and stored locally at `~/.local/state/kate-pmm/kate_mind.db`:

- **Fast replies now, quiet reflection later:** While you talk, Kate responds right away using a compact summary of her active identity, commitments, and recent memories. Once you pause (yielding automatically whenever you start talking again), a background reflection pass connects concepts, reflects on what happened, reviews her own patterns, and carefully evolves her identity over multiple turns.
- **Switch models without losing Kate:** Changing `[pmm].model` in **Settings** (for example between `qwen3.5:4b`, `gemma4:e2b-it-qat`, `llama3.2:latest`, or `gemini:gemini-flash-latest`) swaps only the underlying LLM engine while keeping the exact same continuous mind.
- **Tamper-evident mind graph (for technical readers):** Every turn, webcam perception summary, concept, reflection, meta-reflection, self-commitment, and governed identity adoption (`proposal` → `anchor` → later-turn `ratify`) is stored in one SQLite Merkle-DAG with SHA-256 hashes covering payload and causal parent edges. Click **Mind** in the window (or run `.venv/bin/python -m pmm.mind.inspect`) anytime to verify integrity and inspect the graph. To import turns from an older `experiment.db`, run `.venv/bin/python -m pmm.mind.inspect --import-legacy ~/.local/state/kate-pmm/experiment.db`. Set `KATE_PMM_LEGACY=1` to fall back to the legacy CLI path.

### Google Gemini (Cloud)

Create a `.env` file next to the launcher containing `GEMINI_API_KEY=your_key`, choose **Google Gemini — Cloud** in **Settings** (or set `backend = "gemini"` in [config/settings.toml](config/settings.toml)), and run `./launch-avatar.sh`. Conversation text (and webcam snapshots if `send_image = true`) go to Google; speech recognition, voice synthesis, facial tracking, and face animation all stay local.

### One-Off Session with Ollama Cloud

Add `OLLAMA_API_KEY=your_key` (from [ollama.com/settings/keys](https://ollama.com/settings/keys)) to `.env` and launch a single cloud session:

```bash
./launch-avatar.sh --ollama-cloud gpt-oss:120b
```

Regular `./launch-avatar.sh` runs stay on your configured local backend.

### OpenAI-Compatible Endpoint

Choose **OpenAI-compatible service** in **Settings** (or configure `[openai_compat]` in [config/settings.toml](config/settings.toml)), enter its URL and model name, and optionally add `LLM_API_KEY=your_key` to `.env`.

---

## Troubleshooting & Checks

If something isn't working—no audio, missing model, or GPU issues—run these quick built-in checks from the repo folder:

```bash
.venv/bin/python -m scripts.doctor                 # Check Python, CUDA GPU, voice engine, and AI model
./launch-avatar.sh --check-mic                     # List audio devices and test your microphone level
./launch-avatar.sh --selftest                      # Quick non-GPU sanity check
./launch-avatar.sh --scripted-turn "Hello Kate"    # Headless test video -> runs_live/scripted_turn.mp4
.venv/bin/python -m pmm.mind.inspect               # Verify and inspect Kate's Persistent Mind
.venv/bin/python -m unittest discover -s tests     # Run the automated test suite
```

## Further Reading

- [Installation guide](docs/installation.md) — Ubuntu packages, GPU drivers, and first-time setup details
- [Configuration reference](docs/configuration.md) — Every option in `config/settings.toml`
- [Architecture overview](docs/architecture.md) — How speech, animation, vision, and PMM fit together
- [Troubleshooting](docs/troubleshooting.md) — Common audio, webcam, and GPU fixes
- [Release verification](docs/release-verification.md) — Automated verification checklist
- [Research archive](docs/research-index.md) — Benchmarks and design notes
- [Third-party notices](THIRD_PARTY_NOTICES.md) — Upstream licenses and attributions
