<!-- esasim: cover -->
![K.A.T.E.](assets/cover.svg)
<!-- /esasim: cover -->

# K.A.T.E. — Kinetic Avatar for Thought and Expression

Talk to a local animated avatar that can hear you, see your webcam and remember earlier conversations. After you confirm the webcam preview and vision status, try asking what you're holding. The avatar opens on **the worker's desktop**, so use the computer you're sitting at.

**Research preview.** Launch starts the microphone and camera. Use a private space and get permission from anyone in view. The Check and Verify actions leave both devices closed.

## Before you run

- Use an Ubuntu 24.04 or 26.04 x86-64 desktop with AVX2, a working NVIDIA driver, microphone, speakers and webcam. Allow 40 GiB free for a fresh install, including temporary downloads. The original demo ran on Ubuntu 26.04 with an RTX 3080 (10 GB) and 32 GB RAM.
- Follow the [system prerequisites](https://github.com/scottonanski/conversational-avatar/blob/5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78/docs/installation.md) for the Ubuntu libraries and uv. Include tar and zstd. Skip the standalone Ollama instructions. No system Ollama service, manual model pull or cloud key is required.
- Pair an [EsaSim worker](https://esacode.com/docs/install-local-worker) and allow project code only after reviewing it. Use the native runner in your desktop session. If the worker is running as a service, stop that instance first. From the paired worker folder run `./esasim-worker run` as your regular user. Keep that terminal open. On Ubuntu 26.04 we built the worker from source because the prebuilt binary needed libjsoncpp.so.25.

Use the 40 GiB allowance above even if the original block tooltip says 20 GiB. Install and Verify need access to your desktop audio server because KATE checks PortAudio. They can run without a display when your audio session is accessible. Launch requires a desktop session.

## Start here

1. Select your desktop under **Compute**. Run **01 - KATE Desktop Check**. Check the logs for NVIDIA, a display (Wayland or X11), desktop audio and camera visibility. These checks do not open devices. If the display and audio are missing, check that the worker is running in a terminal on your desktop.
2. Open **02 - KATE Ubuntu Setup and Launch** in Blueprint. Select the block and find **Action**. If the public copy is read-only, clone it into your workspace first. EsaSim may require a GitHub connection to clone.
3. Start with **Check**. Read the log for missing prerequisites, even if the job succeeded. Resolve any missing items before continuing.
4. Choose **Install**, wait for **Saved**, then press **Run**. The worker downloads K.A.T.E. at 5a1c2f2, a private Ollama runtime and the Qwen3.5 4B model and vision projector by SHA-256. It runs setup.sh --pmm, then separately creates .venv-gnm with Python 3.12, Google GNM at 69a73d4 and OpenCV. Running setup.sh alone skips this vision step. Run Install once even if you used the earlier edition.
5. Choose **Verify**, wait for **Saved**, then **Run**. The block runs scripts.doctor, then checks the bundled portrait with GNM and Qwen. Look for both **GNM portrait inference passed** and **Qwen portrait request passed** followed by a successful job. The first Qwen image request can take a few minutes. Neither test opens the webcam or verifies live object recognition.
6. Choose **Launch**, wait for **Saved**, then **Run**. Look for the avatar window on your desktop. Check the webcam preview and say hello. Close the window to finish the job. Return Action to **Check** to avoid starting the camera on your next run.

## Privacy and limitations

The block starts a private Ollama 0.40.26 server on loopback for Install, Verify and Launch and stops it on normal exit. It checks the pinned Qwen files before use. Keep the default PMM model selected. The separate demo install lives under `~/.local/share/kate-esasim/`. Conversation history, perception summaries and reflections persist in `memory/kate_mind.db` there. Keep this database private. EsaSim receives job logs and status. Avoid sharing logs containing personal information.

Recognition and recall can be wrong. The Mind panel shows generated reflections and stored history. Its integrity check cannot establish that a recollection is accurate.

[Source and setup](https://github.com/scottonanski/conversational-avatar) · [Third-party notices](https://github.com/scottonanski/conversational-avatar/blob/5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78/THIRD_PARTY_NOTICES.md) · [Google GNM](https://github.com/google/GNM)

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Scott ONanski's workspace (Research).

### Blueprints in this repository

- [01 - KATE Desktop Check](blueprints/01-kate-desktop-check.json) · 1 block · version 1
- [02 - KATE Ubuntu Setup and Launch](blueprints/02-kate-ubuntu-setup-and-launch.json) · 1 block · version 21

### Workspace blocks it uses

- [KATE Desktop Check](blocks/ws-kate-desktop-check) · version 1
- [KATE Ubuntu Setup and Launch](blocks/ws-kate-ubuntu-setup-and-launch) · version 1

Keys pasted in blocks (secret settings) are not saved here. Datasets, results and the team stay in EsaSim.
