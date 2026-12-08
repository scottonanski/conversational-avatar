# K.A.T.E.

K.A.T.E. is a local desktop avatar. Talk into your microphone or type a message. Cactus Whistle transcribes speech locally on the CPU, a language model generates the reply, Kokoro speaks it, and StatefulFLOAT animates the portrait while it talks.

![The K.A.T.E. desktop window](docs/kate-desktop.png)

## Install

Use an Ubuntu 24.04 or 26.04 LTS x86-64 desktop with an AVX2 CPU, a working NVIDIA driver compatible with CUDA 12.6, an active audio session, and at least 20 GiB free for setup. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download/linux) and start Ollama. The [installation guide](docs/installation.md) lists system packages.

```bash
git clone https://github.com/scottonanski/conversational-avatar.git facial-animation
cd facial-animation
./setup.sh
```

Setup builds Kate's own Python environment, fetches and verifies the speech and animation files, and asks before downloading a missing Ollama model. Rerun the same script to repair an incomplete installation.

## Run

```bash
./launch-avatar.sh
```

Speak when Kate shows **Listening**, or type a message and press Enter. Use **Stop** to interrupt a reply. Use **Settings** to choose an AI provider and model. For voice, portrait, and other options, edit [config/settings.toml](config/settings.toml) and restart Kate. See the [configuration guide](docs/configuration.md).

## Run one session with Ollama Cloud

Save your [Ollama API key](https://ollama.com/settings/keys) as `OLLAMA_API_KEY=your_key` in the Git-ignored `.env` next to the launcher. Pass the hosted model name from the cURL example on its Ollama model page.

```bash
./launch-avatar.sh --ollama-cloud gpt-oss:120b
```

This sends conversation text to Ollama Cloud for that session and uses your Ollama account's cloud allowance or credits. Run `./launch-avatar.sh` for the backend in `config/settings.toml`.

## Talk with Google Gemini

Put `GEMINI_API_KEY=your_key` in the Git-ignored `.env` next to the launcher, and set `[conversation] backend = "gemini"` in `config/settings.toml`. Start Kate with `./launch-avatar.sh`. Conversation text and the chat prompt are sent to Google and use your Gemini API quota; speech recognition, voice synthesis, and animation remain local. Choose the model and optional generation settings in `[gemini]` in `config/settings.toml`. To use local Ollama, set `[conversation] backend = "ollama"` and restart.

## Talk to the Persistent Mind Model

```bash
./setup.sh --pmm
./launch-pmm.sh
```

[Persistent Mind Model](https://github.com/scottonanski/persistent-mind-model-v1.0) is a cognitive runtime that builds a conversation from a persistent record of prior experience. Kate ships an independent PMM runtime that manages its own context, identity, experiences and commitments. Kate sends your input to PMM and plays only the dialogue field through speech and animation. PMM processes cognitive controls separately, and Kate plays longer replies in short segments. The ledger survives closing and reopening the app. **PMM recorded** means the turn was saved. Playback has its own completion or interruption status.

See the [architecture](docs/architecture.md), [troubleshooting](docs/troubleshooting.md), [release verification](docs/release-verification.md), [research archive](docs/research-index.md), and [third-party notices](THIRD_PARTY_NOTICES.md).
