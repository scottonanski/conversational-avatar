<!-- esasim: cover -->
![K.A.T.E.](assets/cover.jpg)
<!-- /esasim: cover -->

# K.A.T.E. — Kinetic Avatar for Thought and Expression

KATE is a conversational avatar with speech, webcam vision and persistent memory. **Choose your NVIDIA worker in EsaSim. The worker loads Qwen 3.5 4B directly from a pinned Hugging Face download.** No Ollama installation, model server, Hugging Face login or cloud API key is required.

The **View** tab shows controls, progress and results for both blueprints. The animated face, conversation and camera preview open on the worker’s desktop. Use the computer you are sitting at. **Only Launch starts the microphone and webcam.** Get permission from anyone in view.

## Before the first run

- Use a native Ubuntu 24.04 or 26.04 x86-64 desktop worker with AVX2, an NVIDIA GPU with BF16 support, Python 3.12, a microphone, speakers and a webcam. Allow 40 GiB of free disk space for installation. The reference machine has an RTX 3080 with 10 GB of VRAM and 32 GB of RAM.
- Install the [Ubuntu system libraries and uv](https://github.com/scottonanski/conversational-avatar/blob/5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78/docs/installation.md). Skip the standalone model and desktop setup steps. The EsaSim block handles these.
- Pair an [EsaSim worker](https://esacode.com/docs/install-local-worker). For Launch, run it from your graphical desktop as your regular user. If running as a service, stop that instance first. From the paired worker folder, run `./esasim-worker run` and keep the terminal open. Install and Verify need the desktop audio server for the PortAudio checks. They can run without a display.

## Run KATE

1. Choose your worker under **Compute**. Open **01 - KATE Desktop Check → View** and click **Check desktop**. The report shows which devices and tools the worker can see. It does not open the camera or record audio.
2. Open **02 - KATE Ubuntu Setup and Launch → View**. Select **Check** and click **Run check**. Read the missing items in the panel. If only the display is missing, you can still install and verify.
3. Select **Install** and click **Run install**. Run this once even if you installed a previous release. First use downloads the model, the avatar and its dependencies. The two model files total around 8 GB. The panel shows each stage.
4. Select **Verify** and click **Run verify**. A successful run checks Qwen text generation, CUDA, the installed assets, GNM face detection and a Qwen image request using the bundled portrait. The logs include **GNM portrait inference passed** and **Qwen portrait request passed**. These checks use no live camera images.
5. Select **Launch** and click **Start mic & camera**. Look for KATE on the worker’s desktop. Check the webcam preview before asking what you are holding. Close the desktop window to end the run.

If a job fails, open **Runs → Logs** for the first failed stage. Run Install again to complete an interrupted download. The standard blueprint Run button defaults to Check.

## What the worker runs

- Flow 02 uses [Qwen/Qwen3.5-4B at 851bf6e8](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). It verifies the cached files and loads the model in 4-bit NF4 on the GPU for the duration of the job. The inference environment includes PyTorch 2.11.0, torchvision 0.26.0 and Transformers 5.6.2. The block translates the desktop app’s requests through a temporary loopback connection on the same worker. No separate model service is required.
- The block installs [KATE at 5a1c2f2](https://github.com/scottonanski/conversational-avatar/tree/5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78) and separately creates `.venv-gnm` with Python 3.12, [Google GNM at 69a73d4](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781) and OpenCV 4.12. Running the desktop setup script alone skips the GNM step.
- The installation and caches live under `~/.local/share/kate-esasim/`. Conversation history and reflections persist in `memory/kate_mind.db` there. Use a private worker account. EsaSim receives job logs, progress and device reports. Keep your database private.

Recognition and recall can be wrong. The Mind panel displays generated reflections. The integrity check verifies that the stored history is intact.

[Third-party notices](https://github.com/scottonanski/conversational-avatar/blob/5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78/THIRD_PARTY_NOTICES.md)

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Scott ONanski's workspace (Research).

### Blueprints in this repository

- [01 - KATE Desktop Check](blueprints/01-kate-desktop-check.json) · 2 blocks · version 3
- [02 - KATE Ubuntu Setup and Launch](blueprints/02-kate-ubuntu-setup-and-launch.json) · 2 blocks · version 28

### Workspace blocks it uses

- [KATE Desktop Check](blocks/ws-kate-desktop-check) · version 2
- [KATE Desktop Console](blocks/ws-kate-desktop-console) · version 2
- [KATE Ubuntu Setup and Launch](blocks/ws-kate-ubuntu-setup-and-launch) · version 7

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [covers/kate.webp](assets/covers/kate.webp) · 82 KB

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
