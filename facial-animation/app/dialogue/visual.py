"""Visual — photographic listening engine + FlashHead speaking slot.

Listening (NOW): reuses the Engine from app/interactive.py — idle walk with
banked morph bridges. Measured, no GPU model in the loop.

Speaking (SLOT): SoulX-FlashHead drives lip-sync from TTS audio. NOT wired
yet — measured blocker below. Until then speaking = listening walk flagged
as speaking so A/V sync work can proceed without faking lip motion.

Measured FlashHead requirements (Soul-AILab/SoulX-FlashHead, Apache-2.0):
  python 3.10, torch 2.7.1 CUDA, flash_attn 2.8 build (needs nvcc/ninja),
  wav2vec2-base-960h + 1.3B weights from HuggingFace (~4-6 GB download),
  Lite ~6.4 GB VRAM / 96 FPS on RTX 4090. This box: RTX 3080 10 GB,
  driver 595.99 OK, but NO nvcc, NO torch, NO weights. Install is a
  separate heavyweight step — not smuggled into this change.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

FLASHHEAD_AVAILABLE = False
FLASHHEAD_REASON = ("not installed: needs torch 2.7.1+CUDA, flash_attn "
                    "(requires nvcc — absent), + SoulX-FlashHead-1_3B weights")


def try_enable_flashhead():
    """Honest stub: reports why FlashHead is unavailable. No guessing."""
    return False, FLASHHEAD_REASON


class TalkingVisual:
    """Narrow interface for the coordinator: set_speaking + step."""

    def __init__(self):
        from interactive import Engine
        self.engine = Engine()
        self.speaking = False

    def set_speaking(self, on):
        self.speaking = bool(on)

    def step(self):
        kind, payload, info = self.engine.step()
        if self.speaking:
            info = info + " [speaking-placeholder: listening walk, no lip-sync]"
        return kind, payload, info
