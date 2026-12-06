# Configuration

Edit `config/settings.toml` in the application root, then restart Kate. Use the model tag shown by `ollama list`. Run setup again if you need to download the selected model.

| Setting | What it changes |
| --- | --- |
| `[conversation].backend` | Default conversation backend. The PMM launcher selects PMM for that run. |
| `[ollama].model`, `[ollama].url` | Ordinary chat model and Ollama server. The default is `qwen2.5:1.5b`. Ordinary chat uses CPU inference by default. |
| `[pmm].model`, `[pmm].ollama_url` | PMM model and local Ollama server. The default model is `ollama:granite4.2:8b`. |
| `[voice].voice`, `[voice].language` | Kokoro voice and language. The default is `bf_lily` with `en-gb`. Another English voice to try is `af_heart` with `en-us`. |
| `[animation].portrait`, `[animation].sampling_steps` | Portrait image and FLOAT sampling steps. Relative paths start at the installation directory. |
| `[speech_recognition]`, `[audio]` | The local Whisper model, transcription device and precision, hands-free mode and echo cancellation. |

`config/prompts/chat.txt` is the ordinary chat primer. PMM uses its own prompts and ledger. Kate's default ledger is `~/.local/state/kate-pmm/experiment.db` under the desktop's XDG state directory. Existing launches using a custom ledger path keep that override. Each of these files belongs to its local installation or user account. Keep personal ledger databases out of Git.

`config/models.lock.toml` records immutable URLs and integrity information for setup-managed files. The `echo` backend is for diagnostics. The existing `openai_compat` backend can still use its provider URL, model and token from the environment.
