"""Check the desktop runtime and its configured model without starting a conversation."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen

from app.config import ROOT, settings
from app.chat.pmm import ollama_target
from scripts.install_assets import AUDIO_DIR, asset_errors


def model_target():
    config = settings()
    backend = os.getenv("CHAT_BACKEND", config["conversation"]["backend"])
    if backend == "pmm":
        return ollama_target()
    if backend == "ollama":
        return (os.getenv("AVATAR_OLLAMA_URL", config["ollama"]["url"]),
                os.getenv("AVATAR_OLLAMA_MODEL", config["ollama"]["model"]))
    return None


def model_ready(pull=False, interactive=False):
    target = model_target()
    if target is None:
        return
    url, model = target
    try:
        with urlopen(url.rstrip("/") + "/api/tags", timeout=4) as response:
            installed = {entry["name"] for entry in json.load(response)["models"]}
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"Ollama at {url} is unavailable. Start Ollama or check config/settings.toml. {error}") from error
    tag = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
    if model in installed or tag in installed:
        return
    if urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1") and shutil.which("ollama"):
        if interactive and not pull and sys.stdin.isatty():
            pull = input(f"Download {model} with Ollama? [y/N] ").strip().lower() in ("y", "yes")
        if pull:
            subprocess.run(["ollama", "pull", model], env={**os.environ, "OLLAMA_HOST": url}, check=True)
            return
    raise ValueError(f"Ollama at {url} does not have {model}. On that host, run ollama pull {model}.")


def check_runtime(*, verify=False, check_model=True):
    config = settings()
    portrait = ROOT / config["animation"]["portrait"]
    whisper = ROOT / config["speech_recognition"]["model"]
    if not portrait.is_file():
        raise ValueError(f"Portrait missing at {portrait}. Check [animation].portrait in config/settings.toml.")
    if missing := asset_errors(verify=verify):
        raise ValueError("Missing or invalid assets. Run ./setup.sh. Affected paths: " + ", ".join(missing))
    if not all((whisper / name).is_file() for name in ("config.json", "model.bin", "tokenizer.json")):
        raise ValueError(f"Whisper model missing at {whisper}. Check [speech_recognition].model or run ./setup.sh.")
    if not os.access(AUDIO_DIR / "audiocpp_server", os.X_OK):
        raise ValueError("audio.cpp is not executable. Run ./setup.sh to repair it.")
    if check_model:
        model_ready()


def verify_installation(args):
    check_runtime(verify=True, check_model=False)
    import sounddevice
    import torch
    from PySide6 import QtWidgets
    from faster_whisper import WhisperModel
    from app.animation.stateful_float import StatefulFLOAT

    if not torch.cuda.is_available():
        raise ValueError("PyTorch cannot access an NVIDIA CUDA device. Check nvidia-smi and the NVIDIA driver.")
    linked = subprocess.check_output(["ldd", str(AUDIO_DIR / "audiocpp_server")], text=True)
    if "not found" in linked:
        raise ValueError("audio.cpp has missing shared libraries. Check ldd third_party/audio.cpp/audiocpp_server.")
    model_ready(args.pull_models, args.interactive)
    print(f"Kate installation verified with Python {sys.version.split()[0]}, CUDA {torch.version.cuda},"
          f" {torch.cuda.get_device_name()}.")
    print("Launch with ./launch-avatar.sh or ./launch-pmm.sh.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull-models", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    try:
        verify_installation(parser.parse_args())
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        sys.exit(f"Kate setup check failed. {error}")
