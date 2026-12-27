# K.A.T.E.

Kate is a conversational avatar for Linux. Speak into your microphone or type a message. Kate answers out loud, with facial expressions and lip movement timed to her voice. You can interrupt her mid-sentence and take the conversation in a new direction.

The default setup uses **Qwen through local Ollama** for replies and **Persistent Mind Mode (PMM)** for memory across sessions. Speech recognition, voice synthesis and face animation run on your computer. A webcam and a cloud account are optional.

[Install](#install) · [First conversation](#first-conversation) · [Facial animation](#facial-animation) · [Memory and providers](#memory-and-providers) · [Webcam and privacy](#webcam-and-privacy) · [Troubleshooting](#troubleshooting)

![Kate's desktop window showing her portrait, conversation history and microphone controls](docs/kate-desktop.png)

## Install

### 1. Check your computer

| Requirement | What you need |
| --- | --- |
| System | Ubuntu 24.04 or 26.04 LTS on x86-64 with an AVX2-capable CPU |
| Graphics | An NVIDIA GPU with a driver that supports CUDA 12.6. The development machine uses an RTX 3080 with 10 GiB of VRAM. Larger language models may need more. |
| Storage | At least 20 GiB free for first setup. Allow additional space for Ollama models and optional training runs. |
| Audio | A desktop session with PipeWire or PulseAudio, speakers or headphones, and a microphone for voice input |

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download/linux). Start Ollama, then install the Ubuntu packages and check that your GPU and model server are reachable.

```bash
sudo apt update
sudo apt install git curl ffmpeg pulseaudio-utils util-linux libportaudio2 \
  libxcb-cursor0 libxkbcommon-x11-0 libegl1 libgl1 libopengl0
nvidia-smi
ollama list
```

An empty model list is fine. Setup can download the default model.

### 2. Get Kate and run setup

```bash
git clone https://github.com/scottonanski/conversational-avatar.git
cd conversational-avatar
./setup.sh
```

Setup initializes Fast-FLOAT, creates a Python 3.10 environment in `.venv`, downloads and verifies about 3 GB of speech and animation assets, and checks CUDA and Ollama. Accept the prompt to download `qwen3.5:4b` if it is missing. For unattended setup, use `./setup.sh --pull-models`.

You can rerun setup after an interrupted download. See the [installation guide](docs/installation.md) for remote Ollama servers and setup options.

### 3. Launch

```bash
./launch-avatar.sh
```

The normal launcher opens **one Kate**. A fresh installation animates the supplied portrait with Fast-FLOAT. If you have [Kate's trained motion model](#facial-animation), the same command loads it automatically. The comparison videos are separate development recordings.

## First conversation

Wait until the status reads **Listening**. Try saying “Tell me a short story.” While Kate is speaking, ask her to change the ending. To try a typed turn, enter a message and press **Enter**.

| Control | What it does |
| --- | --- |
| **Hands-free mic** | Enables voice input and interruptions. Turn it off to use the message box. |
| **Test mic** and **Test speaker** | Check the selected audio devices. |
| **Settings** | Change the provider and model between turns. The selection is saved for your next launch. |
| **Mind** | Inspect stored memories, commitments and reflections while using PMM. |
| **Webcam PiP** | Show or hide the mirrored camera preview. Camera access has a separate setting. |
| **P** and **Esc** | Press **P** for a full-screen portrait. **Esc** restores the sidebar. With the sidebar visible, **Esc** cancels the current turn. |

## Facial animation

Fast-FLOAT renders Kate's portrait. The trained motion controller adds three behaviors that are easiest to notice during a conversation.

- **While you speak**, Kate can respond to your pauses and tone with a nod, a raised brow or a change in expression. With the webcam tracker installed, she can also respond to visual cues.
- **While Kate speaks**, pronunciation examples guide her lips and jaw. Expressions line up with the words that prompted them. The controller eases her mouth toward rest while preserving the brief closures needed for speech.
- **When you interrupt**, the next movement starts from the pose you just saw. Kate can return to listening without finishing the interrupted expression.

The current fit uses all **2,465 frames from 17 recordings**, including all 145 frames of the head turn. A face tracker supplied 478 landmarks on 2,350 frames. The other 115 still contribute visual motion. Two recordings are identical, so their combined training weight equals one take.

### Using a trained model

The repository includes the training and playback code. The original recordings, extracted images, fitted model and review videos stay outside Git. **Setup does not download the fitted model.**

If you already have a compatible `performance_v2.npz`, put it in `.app-data/recorded_motion/` under the project root and restart Kate. Leave `recorded_motion`, `recorded_motion_speech` and `cached_idle` enabled in [config/settings.toml](config/settings.toml). The model must match the portrait and Fast-FLOAT checkpoint.

To check which renderer settings Kate used, run this after opening the app.

```bash
grep -E 'KATE performance active|Trained motion is unavailable|Unable to load KATE performance|KATE motion unavailable' /tmp/her.log | tail -1
```

`KATE performance active` confirms the model loaded. A missing or incompatible model leaves Fast-FLOAT running on its own. The [motion guide](docs/learned-motion.md) explains training, verification, head-turn limits and how to make comparison videos.

## Memory and providers

**PMM is the default.** It uses `qwen3.5:4b` on the local Ollama server and keeps a local history across sessions. You can change the model in **Settings** while keeping the same memory database. To use session-only chat, choose **Ollama — Local**.

| Choice | How to use it |
| --- | --- |
| **PMM** | Select **PMM** in Settings or run `./launch-pmm.sh` to select it for one launch. The [bundled runtime](pmm/PROVENANCE.md) needs no separate checkout. |
| **Ollama — Local** | Download a model with `ollama pull <model>`, then enter its exact tag from `ollama list`. |
| **Google Gemini — Cloud** | Set `GEMINI_API_KEY` and select **Google Gemini — Cloud**. |
| **OpenAI-compatible service** | Enter the service URL and model name in Settings. Set `LLM_API_KEY` if the service requires one. |
| **Ollama Cloud** | Set `OLLAMA_API_KEY` and run `./launch-avatar.sh --ollama-cloud gpt-oss:120b`. This applies to that launch only. |

Put any API keys in a Git-ignored `.env` file next to `launch-avatar.sh`. A remote provider receives conversation text and applicable context, which can include memory, camera cues or images. Use a local provider if you want the conversation to stay on your computer.

### Where memory lives

The default database is `~/.local/state/kate-pmm/kate_mind.db`. Close Kate before backing it up. To inspect the graph and check its integrity from the terminal, run `.venv/bin/python -m pmm.mind.inspect`. See [configuration](docs/configuration.md) for storage overrides, the legacy database, voice and animation settings.

## Webcam and privacy

Kate works without a webcam. The optional Google GNM tracker runs separately in a Python 3.12 environment. It estimates head pose and expressions locally and can show a mirrored preview.

**Before installing the tracker**, review `[vision]` in [config/settings.toml](config/settings.toml). The supplied settings enable the camera and allow fresh images to be attached to requests for supported models once the tracker is available.

| What you want | Setting |
| --- | --- |
| Disable camera access | `enabled = false` |
| Keep tracking and preview, omit images from model requests | `send_image = false`. Text descriptions of visual cues can still be included. |
| Hide only the preview | `show_preview = false` or the **Webcam PiP** toggle |

To install the tracker, run the following from the project root and restart Kate.

```bash
uv venv --python 3.12 .venv-gnm
uv pip install --python .venv-gnm/bin/python \
  "google-gnm[predict] @ git+https://github.com/google/gnm.git@69a73d4e70c0daacdb2af9e71cc8e52260868781" \
  opencv-python
```

`GNM: no-venv` means the tracker environment is missing. `GNM: no-cam` means it could not open the camera. The [troubleshooting guide](docs/troubleshooting.md) covers camera selection and other device issues.

## Troubleshooting

Run these checks from the project root after setup.

| Symptom or task | Command |
| --- | --- |
| Check installed assets, CUDA and the configured local model | `.venv/bin/python -m scripts.doctor` |
| Check the launcher without loading the face or language model | `./launch-avatar.sh --selftest` |
| List audio devices and sample the microphone level | `./launch-avatar.sh --check-mic` |
| Check GPU memory and loaded Ollama models | `nvidia-smi` and `ollama ps` |
| Run the automated tests without opening a desktop window | `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests` |

For a full conversation test, run `./launch-avatar.sh --scripted-turn "Hello Kate"`. This sends a real turn to the selected provider, can update PMM memory, and replaces `runs_live/scripted_turn.mp4` and `runs_live/scripted_strip.png`.

## Project guides

- [Installation](docs/installation.md) and [troubleshooting](docs/troubleshooting.md)
- [Configuration reference](docs/configuration.md) and [runtime architecture](docs/architecture.md)
- [Motion training and visual verification](docs/learned-motion.md)
- [Release checks](docs/release-verification.md) and [research archive](docs/research-index.md)
- [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md)
