"""Install the pinned Cactus native CPU engine for standalone transcription."""
import hashlib
from pathlib import Path

from app.config import ROOT

ENGINE_DIR = ROOT / ".app-data/cactus"
ENGINE_SHA256 = "239f2e5d2b7b58c82a6b2a6b2d226847db05b526394b5abe2fa732f798f7f1c9"


def install():
    library = ENGINE_DIR / "libcactus.so"
    if library.is_file() and hashlib.sha256(library.read_bytes()).hexdigest() == ENGINE_SHA256:
        return
    from cactus.agent.fetch import fetch_library

    path = Path(fetch_library(dest_dir=str(ENGINE_DIR)))
    if hashlib.sha256(path.read_bytes()).hexdigest() != ENGINE_SHA256:
        path.unlink(missing_ok=True)
        raise ValueError("Cactus engine checksum mismatch")


if __name__ == "__main__":
    install()
