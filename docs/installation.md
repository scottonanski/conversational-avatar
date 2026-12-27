# Installation

Install the system prerequisites once on an Ubuntu 24.04 or 26.04 LTS x86-64 desktop.

```bash
sudo apt install git curl ffmpeg pulseaudio-utils util-linux libportaudio2 libxcb-cursor0 libxkbcommon-x11-0 libegl1 libgl1 libopengl0
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download/linux) using their instructions. Check that `nvidia-smi` reports your NVIDIA card and `ollama list` can reach the server. A desktop session with a selected mic and speaker is needed for live voice. Setup checks for an AVX2 CPU, NVIDIA GPU and 20 GiB free at first install. The CUDA 12.6 libraries used by PyTorch are locked with the Python environment.

Follow the [README installation steps](../README.md#install). The installation lives in your clone. It fetches a pinned source revision of Fast-FLOAT, CPython 3.10.20 and the locked Python environment, and verifies the download size and SHA-256 of each pinned voice, speech and animation asset. The asset download totals approximately 3.0 GB, before Python packages and Ollama models. Ollama manages the language model separately. The optional [webcam tracker](../README.md#webcam-and-privacy) and [trained motion model](learned-motion.md) have separate installation steps.

Run `./setup.sh --pmm` to also check the PMM model. Setup can offer to pull a missing model from a terminal. To explicitly approve pulls for unattended setup, use `./setup.sh --pull-models` or `./setup.sh --pmm --pull-models`. For a remote Ollama server, install the model on that server.

Each launcher can be invoked by absolute path from any working directory. Setup does not edit system services or open the PMM ledger. Back up the ledger with Kate closed before upgrades. See the [configuration guide](configuration.md) for the storage location.
