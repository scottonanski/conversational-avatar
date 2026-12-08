# Configuration

Open **Settings** in K.A.T.E. to choose the AI provider and model. The choice is saved in `config/settings.toml` and applies to the next turn. Wait until K.A.T.E. is listening before saving. For Ollama, use the model tag shown by `ollama list`; install the model separately if needed. Other settings can be edited in the TOML file; restart K.A.T.E. after editing it directly.

| Setting | What it changes |
| --- | --- |
| `[conversation].backend` | Default conversation backend. The PMM launcher selects PMM for that run. |
| `[gemini].model` | Gemini model; the supplied default is `gemini-flash-latest`. |
| `[gemini].temperature`, `top_p`, `top_k`, `max_output_tokens` | Optional generation settings. Uncomment and edit the examples to override the model's defaults; supported values can vary by model. |
| `[openai_compat]` | Optional URL, model, maximum reply tokens and temperature for a compatible chat completions endpoint. |
| `[ollama].model`, `url` | Ordinary chat model and Ollama server. |
| `[ollama].context_size`, `gpu_layers`, `cpu_threads`, `max_reply_tokens`, `temperature` | Local Ollama inference and reply settings. `gpu_layers = -1` lets Ollama choose GPU layers. Cloud sessions use temperature but not the local hardware and context settings. |
| `[pmm].model`, `[pmm].ollama_url` | PMM model and local Ollama server. |
| `[voice].voice`, `[voice].language` | Kokoro voice and language. The default is `bf_lily` with `en-gb`. Another English voice to try is `af_heart` with `en-us`. |
| `[animation].portrait`, `[animation].sampling_steps` | Portrait image and FLOAT sampling steps. Relative paths start at the installation directory. |
| `[speech_recognition]`, `[audio]` | The local Whistle model path, hands-free mode and echo cancellation. Whistle runs on the CPU. |
| `[audio].microphone_source`, `speaker_sink` | Optional PipeWire device names used for echo cancellation; otherwise Kate selects devices automatically. |

`config/prompts/chat.txt` is the ordinary chat primer. PMM uses its own prompts and ledger. Kate's default ledger is `~/.local/state/kate-pmm/experiment.db` under the desktop's XDG state directory. Existing launches using a custom ledger path keep that override. Each of these files belongs to its local installation or user account. Keep personal ledger databases out of Git.

Keep credentials in the Git-ignored `.env`, including `GEMINI_API_KEY`, `OLLAMA_API_KEY`, and optionally `LLM_API_KEY`; never put them in TOML. Set non-secret options in TOML. The Ollama Cloud launch option selects its model for that session.

`config/models.lock.toml` records immutable URLs and integrity information for setup-managed files. The `echo` backend is for diagnostics.
