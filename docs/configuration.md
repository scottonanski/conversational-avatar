# Configuration

Open **Settings** in K.A.T.E. to choose the AI provider and model. The choice is saved in `config/settings.toml` and applies to the next turn. Wait until K.A.T.E. is listening before saving. For Ollama, use the model tag shown by `ollama list`. Install the model separately if needed. Restart K.A.T.E. after editing the TOML file directly.

The supplied configuration selects PMM with the local Ollama model `qwen3.5:4b`. In PMM, you can change the engine without moving the database. A model name such as `gemini:gemini-flash-latest` uses Gemini and sends the relevant conversation and memory context to Google. To use ordinary session-only chat, select **Ollama — Local** instead of PMM.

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
| `[animation].portrait`, `[animation].sampling_steps` | Portrait image and FLOAT ODE sampling steps (default `10`). Relative paths start at the installation directory. |
| `[animation].use_fp16`, `cached_idle` | FP16 runs the renderer with CUDA autocast. Cached idle builds forward gestures in memory. Responses to the speaker and transitions back from speech use brief GPU renders. |
| `[animation].recorded_motion`, `recorded_motion_cache`, `recorded_motion_speech`, `recorded_motion_speech_weight` | The normal launcher loads [Kate's trained motion model](learned-motion.md) from `.app-data/recorded_motion/performance_v2.npz`. Keep cached idle on for listening responses. The speech switch enables refinement. The positive weight scales pronunciation corrections. Zero disables speech refinement. Restart to reload the model. |
| `[animation].a_cfg_scale`, `e_cfg_scale`, `emotion_mode` | Optional expression and lip-sync controls. `emotion_mode` accepts `"tone_gnm"` (calibrated continuous soft emotion vectors with per-frame ramping and contextual GNM cues, offloading unused Wav2Vec2 emotion weights to CPU), `"s2e"` (audio-only speech emotion), or `"neutral"`. |
| `[vision].enabled`, `send_image`, `show_preview`, `preview_fps`, `camera_index`, `gnm_python`, `fps` | Optional `[vision]` table for the CPU-only Google GNM v4.0 webcam sidecar. `gnm_python` defaults to `.venv-gnm/bin/python` (relative to the install directory, or set `KATE_GNM_PYTHON`) with `google-gnm[predict]` and `opencv-python`; `send_image = true` attaches fresh resized webcam JPEGs to vision-capable Ollama, PMM, and Gemini turns; `show_preview = true` streams a mirrored bottom-right webcam self-view in shared memory at up to `preview_fps` (default `60` fps on 720p60 cameras) while GNM inference runs independently at `fps` (default `6`). |
| `[speech_recognition]`, `[audio]` | The local Whistle model path, hands-free mode and echo cancellation. Whistle runs on the CPU. |
| `[audio].microphone_source`, `speaker_sink` | Optional PipeWire device names used for echo cancellation; otherwise Kate selects devices automatically. |

`config/prompts/chat.txt` is Kate's shared conversational voice prompt, used by both ordinary chat (which appends a session-only memory note) and default Merkle PMM System 1 speech (which appends graph-context rules from `pmm/mind/cognition.py`). System 2 reflection and meta-reflection prompts live in `pmm/mind/cognition.py`. Legacy PMM (`KATE_PMM_LEGACY=1`) uses `pmm/runtime/prompts.py`. The persistent mind database is stored by default at `~/.local/state/kate-pmm/kate_mind.db` (or `experiment.db` when `KATE_PMM_LEGACY=1`) under the desktop's XDG state directory. Existing launches using a custom database path keep that override. Each of these files belongs to its local installation or user account. Keep personal databases out of Git.

Keep credentials in the Git-ignored `.env`, including `GEMINI_API_KEY`, `OLLAMA_API_KEY`, and optionally `LLM_API_KEY`; never put them in TOML. Set non-secret options in TOML. The Ollama Cloud launch option selects its model for that session.

`config/models.lock.toml` records immutable URLs and integrity information for setup-managed files. The `echo` backend is for diagnostics.
