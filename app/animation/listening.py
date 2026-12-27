"""Causal listening decisions and brief responses in the trained motion basis.

The demonstrations supervise motion, not conversational turn timing. A small
policy handles timing using only evidence already available on this turn.
No speech recognition, language model or further camera capture is required.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from app.animation.learned_motion import ATTENTION, bounded, ease_motion, ramp, remove_axes


@dataclass(frozen=True)
class Beat:
    kind: str
    strength: float


class VoiceProsody:
    """Observe 32 ms frames of the existing VAD-gated 16 kHz stream."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tail = np.empty(0, np.float32)
        self.voiced = deque(maxlen=45)
        self.blocks = self.quiet = self.rising = 0

    @staticmethod
    def pitch(block):
        # First strong local peak of normalized autocorrelation. Reject
        # unvoiced segments rather than converting noise into a pitch jump.
        x = block - block.mean()
        corr = np.correlate(x, x, mode="full")[len(x)-1:]
        energy = np.r_[0., np.cumsum(x*x, dtype=np.float64)]
        lag = np.arange(39, 232)
        ac = corr[lag] / np.maximum(1.e-8, np.sqrt(energy[-1-lag]*(energy[-1]-energy[lag])))
        peaks = np.flatnonzero((ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:])) + 1
        if not len(peaks) or ac[peaks].max() < .56:
            return None
        best = peaks[ac[peaks] >= .90*ac[peaks].max()][0]
        return 16000. / lag[best]

    def feed(self, pcm, active):
        if not active:
            self.reset()
            return None
        samples = np.concatenate((self.tail, pcm))
        result = None
        size = 512
        for i in range(0, len(samples)-size+1, size):
            beat = self._step(samples[i:i+size])
            if beat:
                result = beat
        self.tail = samples[len(samples)//size*size:].copy()
        return result

    def _step(self, block):
        self.blocks += 1
        level = float(np.sqrt(np.mean(block*block)))
        baseline = np.median([p[0] for p in self.voiced]) if self.voiced else 0.
        if level < max(.00035, .16*baseline):
            self.quiet += 1
            self.rising = 0
            # A pause in an established phrase can invite acknowledgement.
            # This is earlier than the VAD utterance boundary (14 blocks).
            if self.quiet == 4 and self.blocks >= 28 and len(self.voiced) >= 10:
                samples = np.asarray(self.voiced)
                before = np.median(samples[:-4], axis=0)
                ending = np.median(samples[-4:], axis=0)
                fall = 12.*np.log2(before[1]/ending[1])
                # A falling cadence or tapering volume followed by a pause.
                # Rising questions and steady notes should not elicit nods.
                if 1.7 < fall < 9. or (abs(fall) < 2. and ending[0] < .60*before[0]):
                    return Beat("nod", min(1., .68+.035*max(0., fall)))
            return None
        self.quiet = 0
        pitch = self.pitch(block)
        if pitch is None:
            self.rising = 0
            return None
        reference = np.median([p[1] for p in self.voiced]) if self.voiced else pitch
        change = 12.*np.log2(pitch / reference)
        self.voiced.append((level, pitch))
        if len(self.voiced) < 10 or self.blocks < 19:
            return None
        # Require a sustained local rise, discard obvious octave errors.
        self.rising = self.rising + 1 if 2.6 < change < 9. and level >= .72*baseline else 0
        if self.rising == 2:
            return Beat("brow", min(1., .58+.055*change))
        return None


@dataclass(frozen=True)
class Response:
    slot: int
    kind: str
    strength: float
    source: str

    @property
    def length(self):
        return {"nod": 20, "smile": 33, "brow": 22, "concern": 30}[self.kind]


class Listener:
    """Combine cues on the session clock. Access under the Coordinator lock."""

    def __init__(self):
        self.pending = None
        self.last = {}
        self._cue = None
        self._began = 0
        self._seen = False
        self._reflect_since = None
        self._last_glance = -500
        self._last_sample = -1

    def _offer(self, event):
        if (event.slot - max(self.last.values(), default=-500) < 64
                or event.slot - self.last.get(event.kind, -500) < 185):
            return
        if self.pending is None or event.source == "camera" or self.pending.slot < event.slot-16:
            self.pending = event

    def voice(self, slot, beat):
        if beat and beat.kind == "nod" and self._cue in ("concerned", "shaking head", "looking away"):
            return
        if beat is not None:
            self._offer(Response(slot, beat.kind, beat.strength, "prosody"))

    def observe(self, slot, cue, hearing, phase, listening):
        """Debounce the camera. A held expression gives at most one response."""
        if slot == self._last_sample:
            return
        self._last_sample = slot
        if not listening:
            self.pending = None
            self._reflect_since = None
            self._cue = cue
            self._seen = True
            return
        if cue != self._cue:
            self._cue, self._began, self._seen = cue, slot, False
        if cue in ("concerned", "shaking head", "looking away"):
            if self.pending and self.pending.kind in ("smile", "nod"):
                self.pending = None
        if not self._seen and slot-self._began >= 5:
            self._seen = True
            kind = {"smiling": "smile", "surprised": "brow",
                    "concerned": "concern", "nodding": "nod"}.get(cue)
            if kind:
                self._offer(Response(slot, kind, 1. if hearing else .84, "camera"))
        if phase in ("reflecting", "meta-reflecting") and not hearing and not self.pending:
            if self._reflect_since is None:
                self._reflect_since = slot
        else:
            self._reflect_since = None

    def glance(self, slot, in_progress=False):
        """One thoughtful look at a natural boundary during a long PMM reflection."""
        if self._reflect_since is None:
            return False
        if in_progress and self._last_glance >= self._reflect_since:
            return True
        return (slot-self._reflect_since >= 20 and self._last_glance < self._reflect_since
                and slot-self._last_glance >= 375)

    def glanced(self, slot):
        self._last_glance = slot

    def available(self, slot):
        event = self.pending
        if event and (slot-event.slot > 16 or slot < event.slot):
            self.pending = None
        # Allow a concurrently arriving camera cue to settle before
        # committing an ambiguous acoustic response to the GPU.
        if not self._seen and self._cue in ("smiling", "concerned", "surprised", "nodding"):
            return None
        return self.pending

    def take(self, slot, ready=True):
        event = self.available(slot)
        if not event or not ready:
            return None
        self.pending = None
        self.last[event.kind] = slot
        return event


def _nod_direction(model):
    """Isolate the pitch component of Kate's measured listening movement."""
    ids = sorted(model.enabled.intersection(ATTENTION))
    mask = model.safe[ids] & (model.blink[ids] < .20)
    x = model.observed[ids][mask].astype(float)
    pitch = model.pose[ids, :, 0][mask]
    x -= x.mean(0)
    # Keep the head/neck coupling observed in the recordings. Remove
    # unrelated opening, yaw, roll and blinks from this particular action.
    direction = (pitch-pitch.mean()) @ x @ remove_axes(model.readout[:, [0, 6, 7, 10]])
    gain = direction @ model.readout[:, 5]
    if gain <= 1.e-6:
        return np.zeros(20)
    return direction/gain


def response_path(model, response, original, carry):
    """Predict the response on top of the current forward listening path.

    The initial state comes from the exact imminent handoff. The last two
    codes rejoin the unmodified motion including its velocity and blinks.
    """
    n = len(original)
    phase = (np.arange(n)+1)/n
    t = np.arange(n)
    if response.kind == "nod":
        # One small dip and rebound, with a slower return.
        weight = ramp(phase/.34) * ramp((.87-phase)/.53) - .12*ramp(1-abs(phase-.83)/.17)
        goal = weight[:, None] * (5.3*_nod_direction(model))
    else:
        kind = response.kind
        peak = model.peak(2, "smile" if kind == "smile" else "concern")
        index = np.clip(peak + t - n//3, 0, 144)
        # Only draw from the contiguous closed-mouth run at the peak.
        safe = model.safe[2] & (model.g[2, :, 0] < 2.)
        lo = hi = peak
        while lo > 0 and safe[lo-1]:
            lo -= 1
        while hi < 144 and safe[hi+1]:
            hi += 1
        face = model.facial[2, np.clip(index, lo, hi)]
        if kind == "smile":
            action = .94 * (face @ model.contact)
        elif kind == "concern":
            action = .69 * (face @ model.concern)
        else:
            action = .84 * (face @ model.upper)
        weight = ramp(phase/.34) * ramp((1-phase)/.49)
        goal = weight[:, None] * action
    history = (carry["seam"][0].numpy()-model.portrait_r_s) @ model.direction_Q
    base = (original-model.portrait_r_s) @ model.direction_Q
    path = model.follow(base+response.strength*goal, history[-1], bounded(history[-1]-history[-2], 1.5))
    path = ease_motion(path, .85, history)
    delta = bounded((path-base) @ model.contact, 4.5)
    # A pronounced closed smile can separate the lips in the nonlinear
    # decoder. Compensate for that coupling on the jaw axis alone.
    spread = np.maximum(0., delta @ model.readout[:, 1:2])
    delta -= .35*spread*model.close_axis
    delta += model.turn_correction(base+delta)
    blend = ramp((t+1)/4.) * ramp((n-2-t)/5.)
    return (original + (delta*blend[:, None]) @ model.direction_Q.T).astype(np.float32)
