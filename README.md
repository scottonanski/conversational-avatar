# Conversational Avatar

**Meet Kate, a desktop avatar you can talk to.** Speak into your microphone or type a message. Kate talks back and changes expression as the conversation moves between listening, thinking, and speaking. The default setup runs on your machine.

[Set up Kate](#set-up-kate) · [Talk with Kate](#talk-with-kate) · [Talk to PMM through Kate](#talk-to-pmm-through-kate) · [How it works](#how-it-works)

![Kate’s desktop app with her portrait on the left and conversation and microphone controls on the right](docs/kate-desktop.png)

Kate's portrait comes with the app and appears automatically at launch. Setup downloads the pretrained models she uses.

## Set up Kate

These steps are for an Ubuntu 24.04 desktop with an NVIDIA driver that supports CUDA 12.6, a microphone, and speakers or headphones. The project was developed on an RTX 3080 with 10 GB of VRAM.

### 1. Install the desktop tools and clone the repo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download/linux). Open a terminal and run:

```bash
sudo apt install git curl ffmpeg libportaudio2 pulseaudio-utils libgl1 libegl1 libxcb-cursor0 libxkbcommon-x11-0
git clone --recurse-submodules https://github.com/scottonanski/conversational-avatar.git
cd conversational-avatar
```

### 2. Create the Python environment

Run the remaining setup commands from the repository root. This installs Python 3.10, the pinned fast-float environment with CUDA-enabled PyTorch, and the desktop app's speech and UI packages.

```bash
uv python install 3.10
UV_PROJECT_ENVIRONMENT="$PWD/float-eval/ff" uv sync --project float-eval/fast-float --python 3.10 --frozen
uv pip install --python float-eval/ff/bin/python PySide6 sounddevice faster-whisper==1.2.1
```

### 3. Download the animation and voice models

```bash
float-eval/ff/bin/hf download yuvraj108c/float --local-dir float-eval/checkpoints
float-eval/ff/bin/hf download audio-cpp/audio.cpp-gguf Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf \
  --local-dir soulx-flashhead/models/Kokoro-82M-GGUF
```

Extract the [audio.cpp Linux x64 CPU package](https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7/audio-v0.9.7-bin-ubuntu-x64-cpu-portable.tar.gz) into `soulx-flashhead/` so the server is at `soulx-flashhead/audiocpp_server` with its shared libraries beside it.

### 4. Start Ollama and launch Kate

With Ollama running, download the default conversation model and launch the app. If Ollama is installed without a service, run `ollama serve` in a separate terminal first.

```bash
ollama pull qwen2.5:1.5b
./facial-animation/launch-avatar.sh
```

The first launch also downloads the Faster Whisper speech recognition model. Once Kate is listening, speak into your microphone or type into the conversation panel.

## Talk with Kate

- **Hands-free microphone** is on by default. **Test mic** and **Test speaker** let you verify your devices.
- To interrupt Kate, begin speaking while she is talking. For this to work through speakers, the audio status should show **WebRTC echo cancellation**. The route uses the desktop's PulseAudio-compatible audio service, such as PipeWire with `pipewire-pulse`.
- **Esc** cancels the current reply. The session log is at `/tmp/her.log` if startup or audio needs troubleshooting.

### Choose a conversation model

To try another installed Ollama model for one session, set `AVATAR_OLLAMA_MODEL` when launching. For example, after `ollama pull qwen3.5:4b`:

```bash
AVATAR_OLLAMA_MODEL=qwen3.5:4b ./facial-animation/launch-avatar.sh
```

## Talk to PMM through Kate

The Persistent Mind Model (PMM) generates replies and saves conversation turns in a local database so it can draw on earlier exchanges after a restart. In this experimental mode, Kate turns your speech into text, passes it to PMM, then speaks and animates the reply. [Persistent Mind Model repository](https://github.com/scottonanski/persistent-mind-model-v1.0)

Kate includes the PMM code needed to run a conversation turn. After the standard Kate setup, with Ollama running and `qwen2.5:1.5b` installed, start Kate in PMM mode from the repository root.

```bash
./facial-animation/launch-pmm.sh
```

Kate's PMM sessions use a separate conversation database at `~/.local/state/kate-pmm/experiment.db` by default. Use the same file to continue across restarts. Set `PMM_MODEL` to choose another model. [PMM configuration and playback details](float-eval/LIVE.md#experimental-pmm-backend)

## How it works

Faster Whisper transcribes your speech, Ollama streams Kate's reply, and Kokoro turns each part into speech. StatefulFLOAT animates the portrait and carries facial motion across listening, thinking, and speaking. With the standard launcher, speech and conversation run on the CPU, leaving the GPU for facial animation.

The [live app guide](float-eval/LIVE.md) covers configuration and diagnostics. The [animation research notes](float-eval/EVAL.md) describe how the rendering approach was chosen. Kate's own code is [MIT-licensed](LICENSE). Model weights and upstream components have their own licenses.

Based on the Persistent Mind Model © 2025 Scott O’Nanski. The bundled PMM runtime has its own license. [Bundled PMM source and license](float-eval/vendor/pmm-runtime/README.md)
