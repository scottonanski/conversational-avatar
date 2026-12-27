"""Forward-only latent-closed multi-clip idle & listening motion graph for StatefulFLOAT.

Eliminates reversed boomerang blinks and recognizable 2-second loops while keeping
steady-state idle GPU consumption at ~0%:

  1. A small bank of diverse forward-only clips (either native StatefulFLOAT idle specs or
     opt-in offline-extracted recorded motion segments evaluated at 25 Hz via PCHIP) is
     rendered once via native StatefulFLOAT.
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
    clip_id: int | None = None
    expression_tag: str = "calm"
    recorded: bool = False
    start_pose_norm: float = 0.0
    end_pose_norm: float = 0.0
    end_vel_norm: float = 0.0


class IdleMotionBank:
    """Stochastic forward-only playback manager over hub-closed FLOAT idle clips."""

    def __init__(self, *, seed: int = 2026) -> None:
        self._rng = random.Random(seed)
        self.hub_carry: dict | None = None
        self.clips: dict[str, IdleClip] = {}
        self._recorded_specs: list[Any] = []
        self._bridge: IdleClip | None = None
        self._active: IdleClip | None = None
        self._active_slot: int = 0
        self._last_name: str | None = None
        self._last_clip_id: int | None = None
        self._recent_names: list[str] = []

    @property
    def has_any(self) -> bool:
        return bool(self.clips) or self._bridge is not None or self._active is not None

    def set_recorded_specs(self, specs: list[Any]) -> None:
        """Register opt-in recorded idle/thinking segment specs (empty list keeps standard specs)."""
        self._recorded_specs = list(specs or [])

    def next_missing_recorded_spec(self):
        """Return the next unrendered recorded segment spec, or None if all rendered / disabled."""
        for spec in self._recorded_specs:
            if spec.name not in self.clips:
                return spec
        return None

    def next_missing_spec(self):
        """Return the next synthetic clip spec to render lazily during quiet idle, or None when full."""
        if self._recorded_specs:
            return None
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

    def _record_selection(self, clip: IdleClip) -> None:
        if clip.mood != "bridge":
            self._last_name = clip.name
            self._last_clip_id = clip.clip_id
            self._recent_names.append(clip.name)
            if len(self._recent_names) > 4:
                del self._recent_names[:-4]

    def _choose_next_clip(self, *, state: str, user_cue: str | None, hearing_user: bool) -> IdleClip | None:
        if self._bridge is not None:
            clip = self._bridge
            self._bridge = None
            return clip
        if not self.clips:
            return None

        # Prefer attentive thinking variation when processing user speech or thinking.
        if state == "thinking" or hearing_user:
            thinking = [c for c in self.clips.values() if c.mood == "thinking"]
            if thinking:
                non_repeat = [c for c in thinking if c.name != self._last_name]
                if non_repeat:
                    return self._rng.choice(non_repeat)
                if len(self.clips) == 1 or self._last_name not in {c.name for c in thinking}:
                    return thinking[0]

        listening = [c for c in self.clips.values() if c.mood == "listening"]
        pool = listening or list(self.clips.values())
        if len(pool) == 1:
            return pool[0]

        # Avoid repeating the same take (or the same underlying recorded source clip back-to-back).
        candidates = [c for c in pool if c.name != self._last_name] or pool
        if self._last_clip_id is not None:
            diff_src = [c for c in candidates if c.clip_id != self._last_clip_id]
            if diff_src:
                candidates = diff_src
        # Prefer clips not played in the last 2 turns when enough variety is cached.
        recent_set = set(self._recent_names[-2:])
        fresh = [c for c in candidates if c.name not in recent_set]
        if fresh:
            candidates = fresh

        cue = (user_cue or "").strip().lower()
        if cue == "concerned":
            calm_only = [c for c in candidates if c.name != "warm_a" and c.expression_tag != "warm"]
            if calm_only:
                candidates = calm_only

        # Weight candidates by expression alignment + smooth pose/velocity continuity near hub.
        weights: list[float] = []
        for c in candidates:
            w = 1.0
            if cue in ("smiling", "nodding") and (c.name == "warm_a" or c.expression_tag == "warm"):
                w *= 2.2
            elif cue in ("attentive", "surprised") and c.expression_tag == "attentive":
                w *= 1.5
            # Slightly favor lower entry pose/velocity mismatch for extra-smooth hub transitions.
            w /= (1.0 + 0.08 * c.start_pose_norm + 0.02 * c.end_vel_norm)
            weights.append(max(0.1, w))

        return self._rng.choices(candidates, weights=weights, k=1)[0]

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
            self._record_selection(nxt)

        elapsed = max(0, slot - self._active_slot)
        while elapsed >= len(self._active.frames):
            boundary = self._active_slot + len(self._active.frames)
            nxt = self._choose_next_clip(state=state, user_cue=user_cue, hearing_user=hearing_user)
            if nxt is None:
                i = len(self._active.frames) - 1
                return (self._active.frames[i], self._active.track, i)
            self._active = nxt
            self._active_slot = slot if slot > boundary else boundary
            self._record_selection(nxt)
            elapsed = max(0, slot - self._active_slot)

        return (self._active.frames[elapsed], self._active.track, elapsed)
