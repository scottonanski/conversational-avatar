"""Forward-only latent-closed multi-clip idle & listening motion graph for StatefulFLOAT.

Eliminates reversed boomerang blinks and recognizable 2-second loops while keeping
steady-state idle GPU consumption at ~0%:

  1. A small bank of diverse 3-second forward-only clips (different noise seeds,
     natural irregular blinks, breathing, micro-gaze/posture variation, plus a calm
     attentive thinking variation) is rendered once via native StatefulFLOAT.
  2. Every clip starts from the exact same calm neutral hub latent tail and smoothly
     converges back to that hub tail in FLOAT's 512-D motion latent space BEFORE
     StyleGAN2 decoding — so every frame is a sharp, authentic FLOAT frame and any
     clip transitions seamlessly forward into any other clip with zero pixel crossfades.
  3. Exiting speech renders a brief 1.0 s forward return bridge from the final spoken
     carry directly onto the hub tail, handing cleanly back into the zero-GPU bank.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

# Specification of the resting clip bank: (name, mood, frames, seed, emo_vector, e_cfg)
IDLE_CLIP_SPECS = (
    ("calm_a", "listening", 75, 15, (0.0, 0.0, 0.0, 0.08, 0.92, 0.0, 0.0), 0.90),
    ("warm_a", "listening", 75, 42, (0.0, 0.0, 0.0, 0.22, 0.78, 0.0, 0.0), 0.95),
    ("calm_b", "listening", 75, 107, (0.0, 0.0, 0.0, 0.10, 0.90, 0.0, 0.0), 0.90),
    ("thinking", "thinking", 50, 73, (0.0, 0.0, 0.0, 0.06, 0.80, 0.0, 0.14), 0.95),
)


@dataclass
class IdleClip:
    name: str
    mood: str
    frames: list
    track: Any


class IdleMotionBank:
    """Stochastic forward-only playback manager over hub-closed FLOAT idle clips."""

    def __init__(self, *, seed: int = 2026) -> None:
        self._rng = random.Random(seed)
        self.hub_carry: dict | None = None
        self.clips: dict[str, IdleClip] = {}
        self._bridge: IdleClip | None = None
        self._active: IdleClip | None = None
        self._active_slot: int = 0
        self._last_name: str | None = None

    @property
    def has_any(self) -> bool:
        return bool(self.clips) or self._bridge is not None or self._active is not None

    def next_missing_spec(self):
        """Return the next clip spec to render lazily during quiet idle, or None when full."""
        for spec in IDLE_CLIP_SPECS:
            if spec[0] not in self.clips:
                return spec
        return None

    def set_hub_carry(self, carry: dict) -> None:
        if self.hub_carry is None and isinstance(carry, dict):
            self.hub_carry = {
                k: v.detach().cpu().clone() if hasattr(v, "detach") else v
                for k, v in carry.items()
            }

    def add_clip(self, clip: IdleClip) -> None:
        self.clips[clip.name] = clip

    def queue_bridge(self, clip: IdleClip) -> None:
        """Queue a one-shot forward return bridge (e.g., speech tail -> hub)."""
        self._bridge = clip
        self._active = None

    def reset_playback(self) -> None:
        """Reset active playback cursor on speech entry while keeping cached clips in RAM."""
        self._active = None
        self._bridge = None
        self._active_slot = 0

    def _choose_next_clip(self, *, state: str, user_cue: str | None, hearing_user: bool) -> IdleClip | None:
        if self._bridge is not None:
            clip = self._bridge
            self._bridge = None
            return clip
        if not self.clips:
            return None

        # Prefer attentive thinking variation when processing user speech or thinking.
        if (state == "thinking" or hearing_user) and "thinking" in self.clips:
            if self._last_name != "thinking" or len(self.clips) == 1:
                return self.clips["thinking"]

        listening = [c for c in self.clips.values() if c.mood == "listening"]
        pool = listening or list(self.clips.values())
        if len(pool) == 1:
            return pool[0]

        # Avoid immediate repetition so idle motion feels organic and never loops stiffly.
        candidates = [c for c in pool if c.name != self._last_name] or pool

        # Gently favor soft warmth when the user is smiling/nodding, without forcing sudden shifts.
        cue = (user_cue or "").strip().lower()
        if cue in ("smiling", "nodding") and any(c.name == "warm_a" for c in candidates):
            weights = [2.2 if c.name == "warm_a" else 1.0 for c in candidates]
            return self._rng.choices(candidates, weights=weights, k=1)[0]
        if cue == "concerned":
            calm_only = [c for c in candidates if c.name != "warm_a"]
            if calm_only:
                candidates = calm_only

        return self._rng.choice(candidates)

    def frame_at(
        self,
        slot: int,
        *,
        state: str = "listening",
        user_cue: str | None = None,
        hearing_user: bool = False,
    ) -> tuple[Any, Any, int] | None:
        """Return (frame, track, local_idx) playing 100% forward across hub-closed clips."""
        if self._active is None:
            nxt = self._choose_next_clip(state=state, user_cue=user_cue, hearing_user=hearing_user)
            if nxt is None:
                return None
            self._active = nxt
            self._active_slot = slot
            if nxt.mood != "bridge":
                self._last_name = nxt.name

        elapsed = max(0, slot - self._active_slot)
        while elapsed >= len(self._active.frames):
            boundary = self._active_slot + len(self._active.frames)
            nxt = self._choose_next_clip(state=state, user_cue=user_cue, hearing_user=hearing_user)
            if nxt is None:
                i = len(self._active.frames) - 1
                return (self._active.frames[i], self._active.track, i)
            self._active = nxt
            self._active_slot = slot if slot > boundary else boundary
            if nxt.mood != "bridge":
                self._last_name = nxt.name
            elapsed = max(0, slot - self._active_slot)

        return (self._active.frames[elapsed], self._active.track, elapsed)
