# Troubleshooting

- **Setup reports a missing command or shared library.** Install the prerequisites in the [installation guide](installation.md), then rerun setup. `./.venv/bin/python -m scripts.doctor` rechecks the installed files, imports, CUDA and the default model.
- **Kate cannot find the selected language model.** Check `ollama list`, the URL and tag in `config/settings.toml`, then rerun the matching setup command.
- **CUDA reports insufficient memory.** Close extra Kate windows and use `nvidia-smi` and `ollama ps` to identify other GPU workloads. PMM's language model may share VRAM with FLOAT. The application's error includes the allocator's memory snapshot.
- **The microphone or speakers are silent.** Select the expected devices in Ubuntu's sound settings and confirm their levels. Kate's hands-free echo cancellation uses the desktop audio server. Typed input also exercises conversation, speech and animation.
- **The reply shows PMM recorded but playback is interrupted.** The managed turn reached the ledger. The listening and playback status tells you what happened on Kate's side.
- **Setup was interrupted.** Rerun the same command. It checks existing downloads and retries missing or invalid files.
- **Status bar shows `GNM: no-venv` or `GNM: no-cam`, or Kate says she cannot see you.** Confirm `[vision].enabled = true` and `send_image = true` in `config/settings.toml`, check that `[vision].gnm_python` points to a valid Python 3.12+ environment with `google-gnm[predict]` and `opencv-python`, verify no other app holds `/dev/video0`, and ensure your selected model supports vision (e.g., `qwen3.5:4b`, `gemma4:e2b-it-qat`, or Gemini).
