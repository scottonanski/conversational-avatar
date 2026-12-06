"""Install immutable model assets and only the required audio.cpp runtime files."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import tomli

from app.config import ROOT

CACHE = ROOT / ".app-data/downloads"
AUDIO_DIR = ROOT / "third_party/audio.cpp"


def manifest():
    with (ROOT / "config/models.lock.toml").open("rb") as stream:
        lock = tomli.load(stream)
    if lock.get("version") != 1:
        raise ValueError("Unsupported config/models.lock.toml version")
    return lock


def matches(path, asset, *, verify=True):
    if not path.is_file() or path.stat().st_size != asset["size"]:
        return False
    if not verify:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == asset["sha256"]


def download(target, asset):
    if matches(target, asset):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"Downloading {target.name}", flush=True)
    if not matches(partial, asset):
        if partial.exists() and partial.stat().st_size >= asset["size"]:
            partial.unlink()
        command = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                   "--connect-timeout", "20", "--output", str(partial), asset["url"]]
        result = subprocess.run(command + ["--continue-at", "-"])
        if result.returncode == 33:  # The download host disallowed a byte-range request.
            subprocess.run(command, check=True)
        else:
            result.check_returncode()
    if not matches(partial, asset):
        partial.unlink()
        raise ValueError(f"SHA-256 or size mismatch for {target.name}. Rerun ./setup.sh to retry.")
    partial.replace(target)


def install_audio(asset):
    if all(matches(AUDIO_DIR / item["path"], item) for item in asset["files"]):
        (AUDIO_DIR / "audiocpp_server").chmod(0o755)
        return
    archive_path = CACHE / "audio-v0.9.7.tar.gz"
    download(archive_path, asset)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=AUDIO_DIR) as temp, tarfile.open(archive_path, "r:gz") as archive:
        staging = Path(temp)
        for item in asset["files"]:
            name = item["path"]
            member = archive.getmember("./" + name)
            if not member.isfile() or Path(name).name != name:
                raise ValueError(f"Unexpected audio.cpp archive member {name}")
            target = staging / name
            with archive.extractfile(member) as data, target.open("wb") as output:
                shutil.copyfileobj(data, output)
            if not matches(target, item):
                raise ValueError(f"Hash mismatch inside audio.cpp archive for {name}")
            target.chmod(0o755 if name == "audiocpp_server" else 0o644)
        for path in staging.iterdir():
            path.replace(AUDIO_DIR / path.name)


def asset_errors(*, verify=False):
    lock = manifest()
    files = [(ROOT / entry["path"], entry) for entry in lock["files"]]
    files += [(AUDIO_DIR / entry["path"], entry) for entry in lock["audio_cpp"]["files"]]
    return [str(path.relative_to(ROOT)) for path, entry in files if not matches(path, entry, verify=verify)]


if __name__ == "__main__":
    try:
        lock = manifest()
        for asset in lock["files"]:
            download(ROOT / asset["path"], asset)
        install_audio(lock["audio_cpp"])
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        sys.exit(f"Kate asset installation failed. {error}")
