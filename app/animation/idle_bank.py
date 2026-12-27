"""Forward-only idle gestures, selected from the pose last displayed.

The idle worker renders each gesture once, from the same neutral FLOAT
state and back to it. The controller chooses the next gesture from the
user cue, recent takes and predicted velocity. Speech and cancellation
use a new return trajectory from the last painted frame.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    turn_id: str | None = None


@dataclass
class ReturnWindow:
    clip: IdleClip
    start: int
    slot: int

    @property
    def carry(self):
        return self.clip.track.at(self.start - 1)


@dataclass
class ListeningWindow(ReturnWindow):
    event: Any
    inserted: IdleClip | None = None

    def original(self):
        import numpy as np
        track = self.clip.track
        last = len(self.clip.frames)-1
        return np.stack([track.at(min(i, last))["seam"][0, -1].numpy()
                         for i in range(self.start, self.start+self.event.length)])


class _ResponseTrack:
    """Expose the actual listening samples, including history after a response."""

    def __init__(self, base, start, track, count):
        self.base, self.start, self.track, self.count = base, start, track, count

    def at(self, index):
        i = index-self.start
        if 0 <= i < self.count:
            return self.track.at(i)
        carry = self.base.at(index)
        past = i-self.count+1
        if 0 < past < carry["prev_x"].shape[1]:
            # After the insert, the history can still include its tail.
            import torch
            tail = self.track.at(self.count-1)
            for key in ("prev_x", "prev_wa"):
                carry[key] = torch.cat([tail[key][:, past:], carry[key][:, -past:]], dim=1)
            carry["seam"] = carry["prev_x"][:, -2:].contiguous()
        return carry


class IdleMotionBank:
    """Stochastic forward-only playback manager over hub-closed FLOAT idle clips."""

    def __init__(self, *, seed: int = 2026) -> None:
        self._rng = random.Random(seed)
        self.hub_carry: dict | None = None
        self.clips: dict[str, IdleClip] = {}
        self._recorded_specs: list[Any] = []
        self.transition_cost = None
        self.painted_seam = None
        self._bridge: IdleClip | None = None
        self._reserved_next: IdleClip | None = None
        self._active: IdleClip | None = None
        self._active_slot: int = 0
        self._last_name: str | None = None
        self._last_mood: str | None = None
        self._last_clip_id: int | None = None
        self._recent_names: list[str] = []
        self._seen_thinking: set[str] = set()
        self._recent_clip_ids: list[int] = []
        self._preferred_expression_tag: str | None = None
        self.last_decision: dict[str, Any] | None = None
        self.last_response = None

    @property
    def has_any(self) -> bool:
        return bool(self.clips) or self._bridge is not None or self._active is not None

    @property
    def has_bridge(self) -> bool:
        return self._bridge is not None

    def active_is_thinking(self) -> bool:
        return self._active is not None and self._active.mood == "thinking"

    def active_clip_name(self) -> str | None:
        return self._active.name if self._active is not None else None

    def can_respond(self, slot, listener):
        event = listener.available(slot)
        if not event:
            return False
        clip = self._active
        start = slot-self._active_slot+6+event.length//10
        return (clip is not None and clip.mood == "listening" and clip.track is not None
                and self._bridge is None and self._reserved_next is None
                and 0 < start < len(clip.frames))

    def response_window(self, slot, listener):
        """Render against the known future of the active clip without pausing it."""
        clip = self._active
        if not self.can_respond(slot, listener):
            return None
        # Reserve a runway for the initial decoded batch. If that misses,
        # leave the cached trajectory untouched.
        lead = 6 + listener.pending.length//10
        start = slot-self._active_slot+lead
        event = listener.take(slot)
        return ListeningWindow(clip, start, slot+lead, event) if event else None

    def thinking_continues(self, slot):
        return self.active_is_thinking() and slot < self._active_slot + len(self._active.frames)

    def plan_return(self, slot, length):
        """Start a faster return only if it beats the gesture's natural exit."""
        if not self.active_is_thinking() or self._active.track is None or self._reserved_next:
            return None
        start = slot - self._active_slot + 7
        if start <= 0 or start + length >= len(self._active.frames):
            return None
        return ReturnWindow(self._active, start, slot + 7)

    def accept_return(self, window, frames, track, now):
        if (self._active is not window.clip or self._active_slot != window.slot-window.start
                or self._bridge or self._reserved_next or now > window.slot or track is None):
            return False
        # Keep displaying the original lead-in up to the precise pose
        # used for prediction. The cached clip is available for future looks.
        path = _ResponseTrack(window.clip.track, window.start, track, len(frames))
        self._active = IdleClip("lookaway_exit", "bridge", window.clip.frames[:window.start]+frames, path)
        return True

    def accept_response(self, window, frames, track, now, *, streaming=False):
        """Publish a contiguous prefix once, then append only unseen future frames.

        Frames and their sampler history must advance together. Each event
        belongs to one visit to the clip, never the cached master.
        """
        count = len(frames)
        length = window.event.length
        if count > length or count < (min(10, length) if streaming else length):
            return False
        if window.inserted is not None:
            active = window.inserted
            previous = active.track.count
            if (self._active is not active or self._active_slot != window.slot-window.start
                    or track is not active.track.track or count < previous
                    or self._bridge is not None or self._reserved_next is not None):
                return False
            if count == previous:
                return True
            if now > window.slot + previous:
                return False
            start = window.start + previous
            active.frames[start:window.start+count] = frames[previous:]
            active.track.count = count
            return True
        if (self._active is not window.clip or self._active_slot != window.slot-window.start
                or self._bridge is not None or self._reserved_next is not None
                or now > window.slot or track is None):
            return False
        # A shallow private copy keeps the reusable listening gestures pristine.
        start = window.start
        private = list(window.clip.frames)
        private[start:start+count] = frames
        combined = _ResponseTrack(window.clip.track, start, track, count)
        self._active = replace(window.clip, frames=private, track=combined)
        window.inserted = self._active
        self.last_response = (window.slot, window.event)
        return True

    def set_preferred_expression(self, tag: str | None) -> None:
        """Hint the next attentive listening pick (e.g. gentle warmth after a cheerful reply)."""
        self._preferred_expression_tag = tag

    def set_recorded_specs(self, specs: list[Any]) -> None:
        """Register the trained idle gestures. An empty list selects the plain FLOAT fallback."""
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

    def queue_bridge(self, clip: IdleClip, *, immediate: bool = True) -> None:
        """Queue a one-shot forward return bridge (e.g., speech tail -> hub)."""
        self._bridge = clip
        self._reserved_next = None
        if immediate:
            self._active = None

    def invalidate_bridge(self, turn_id: str | None = None) -> None:
        """Discard any queued (or active) bridge, optionally filtered by turn_id."""
        if self._bridge is not None and (turn_id is None or self._bridge.turn_id == turn_id):
            self._bridge = None
        if self._active is not None and self._active.mood == "bridge" and (
            turn_id is None or self._active.turn_id == turn_id
        ):
            self._active = None
        self._reserved_next = None

    def reset_playback(self) -> None:
        """Reset active playback cursor on speech entry while keeping cached clips in RAM."""
        self._active = None
        self._bridge = None
        self._reserved_next = None
        self._active_slot = 0

    def _record_selection(self, clip: IdleClip, *, reason: str = "selected") -> None:
        self.last_decision = {
            "clip_name": clip.name,
            "mood": clip.mood,
            "clip_id": clip.clip_id,
            "expression_tag": clip.expression_tag,
            "reason": reason,
        }
        if clip.mood != "bridge":
            if clip.mood == "thinking":
                self._seen_thinking.add(clip.name)
            self._last_name = clip.name
            self._last_mood = clip.mood
            self._last_clip_id = clip.clip_id
            self._recent_names.append(clip.name)
            if len(self._recent_names) > 5:
                del self._recent_names[:-5]
            if clip.clip_id is not None:
                self._recent_clip_ids.append(clip.clip_id)
                if len(self._recent_clip_ids) > 4:
                    del self._recent_clip_ids[:-4]

    def _choose_next_clip(self, *, state: str, user_cue: str | None, hearing_user: bool) -> IdleClip | None:
        if self._bridge is not None:
            clip = self._bridge
            self._bridge = None
            return clip
        if self._reserved_next is not None:
            clip = self._reserved_next
            self._reserved_next = None
            return clip
        if not self.clips:
            return None

        listening = [c for c in self.clips.values() if c.mood == "listening"]
        thinking = [c for c in self.clips.values() if c.mood == "thinking"]

        # Active user speech ALWAYS takes priority over a stale thinking state: stay attentive
        # and camera-facing while the user is talking. Reserve deliberate thinking gaze breaks
        # strictly for actual thinking pauses when the user is not speaking.
        if state == "thinking" and not hearing_user and thinking:
            non_repeat = [c for c in thinking if c.name != self._last_name]
            if non_repeat:
                # Penalize recently played thinking takes across states so no gesture repeats mechanically.
                recent_set = set(self._recent_names[-3:])
                fresh = [c for c in non_repeat if c.name not in recent_set]
                options = fresh or non_repeat
                if self.transition_cost:
                    # Sample without replacement, then start a fresh cycle.
                    # Keep pose/velocity matching within the eligible set.
                    unseen = [c for c in non_repeat if c.name not in self._seen_thinking]
                    if not unseen:
                        self._seen_thinking.clear()
                    options = unseen or options
                    weights = [1/(.25+self.transition_cost(self.painted_seam, c)) for c in options]
                    return self._rng.choices(options, weights=weights, k=1)[0]
                return self._rng.choice(options)
            # Only 1 thinking clip exists: allow it if we didn't just play it back-to-back,
            # otherwise interleave an attentive listening clip before thinking again.
            if self._last_name != thinking[0].name or not listening:
                return thinking[0]

        pool = listening or list(self.clips.values())
        if len(pool) == 1:
            return pool[0]

        # Avoid repeating the same take (or the same underlying recorded source clip back-to-back)
        # across state changes.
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
        pref_tag = self._preferred_expression_tag
        self._preferred_expression_tag = None

        if cue == "concerned":
            calm_only = [c for c in candidates if c.name != "warm_a" and c.expression_tag != "warm"]
            if calm_only:
                candidates = calm_only

        # Weight candidates by expression alignment + smooth pose/velocity continuity near hub.
        weights: list[float] = []
        recent_ids = set(self._recent_clip_ids[-2:])
        for c in candidates:
            w = 1.0
            if cue in ("smiling", "nodding") and (c.name == "warm_a" or c.expression_tag == "warm"):
                w *= 2.4
            elif pref_tag and c.expression_tag == pref_tag:
                w *= 2.0
            elif cue in ("attentive", "surprised") and c.expression_tag == "attentive":
                w *= 1.5
            # Penalize repeating recent source clip IDs across states.
            if c.clip_id is not None and c.clip_id in recent_ids:
                w *= 0.65
            if self.transition_cost:
                w /= .25 + self.transition_cost(self.painted_seam, c)
            weights.append(max(0.1, w))

        return self._rng.choices(candidates, weights=weights, k=1)[0]

    def reserve_handoff(
        self,
        current_slot: int,
        lead_frames: int,
        *,
        state: str = "rendering",
        user_cue: str | None = None,
        hearing_user: bool = False,
    ) -> dict[str, Any] | None:
        """Deterministically look ahead `lead_frames` along the live idle trajectory and return
        the exact frame and MotionTrack carry at `current_slot + lead_frames`.

        If the lookahead crosses the end of the active clip, pre-selects `_reserved_next` so
        `frame_at()` follows the exact same forward path into the handoff frame with zero freeze.
        """
        lead = max(0, int(lead_frames))
        if self._active is None:
            return None
        cur_elapsed = max(0, current_slot - self._active_slot)
        target_elapsed = cur_elapsed + lead
        if target_elapsed < len(self._active.frames):
            clip = self._active
            idx = target_elapsed
        else:
            overflow = target_elapsed - len(self._active.frames)
            if self._reserved_next is None:
                # Choose an attentive listening continuation for the handoff
                nxt = self._choose_next_clip(state="listening", user_cue=user_cue, hearing_user=hearing_user)
                self._reserved_next = nxt
            if self._reserved_next is not None and self._reserved_next.frames:
                clip = self._reserved_next
                idx = min(overflow, len(clip.frames) - 1)
            else:
                clip = self._active
                idx = len(clip.frames) - 1
        if clip.track is None:
            return None
        try:
            carry = clip.track.at(idx)
        except Exception:
            return None
        return {
            "handoff_slot": current_slot + lead,
            "frame": clip.frames[idx],
            "track": clip.track,
            "carry": carry,
            "clip_name": clip.name,
            "local_idx": idx,
        }

    def frame_at(
        self,
        slot: int,
        *,
        state: str = "listening",
        user_cue: str | None = None,
        hearing_user: bool = False,
    ) -> tuple[Any, Any, int] | None:
        """Return (frame, track, local_idx) playing 100% forward across hub-closed clips."""
        # If an urgent bridge arrived (e.g., look-away exit or interruption return), hand off now.
        if self._bridge is not None and (self._active is None or self._active.mood != "bridge"):
            nxt = self._bridge
            self._bridge = None
            self._active = nxt
            self._active_slot = slot
            self._record_selection(nxt, reason="bridge_handoff")

        # Clean early exit if a thinking gesture just began at the hub and the user starts speaking
        # or state returns to listening/rendering before Kate looks away.
        if (
            self._active is not None
            and self._active.mood == "thinking"
            and (hearing_user or state in ("listening", "rendering", "ready"))
        ):
            cur_elapsed = max(0, slot - self._active_slot)
            if cur_elapsed <= 3 and any(c.mood == "listening" for c in self.clips.values()):
                nxt = self._choose_next_clip(state="listening", user_cue=user_cue, hearing_user=hearing_user)
                if nxt is not None and nxt.mood == "listening":
                    self._active = nxt
                    self._active_slot = slot
                    self._record_selection(nxt, reason="early_exit_from_thinking")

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
