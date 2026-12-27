"""Small conditional transition model in the frozen FLOAT direction basis.

A frame is a 20-D displacement from its take's closed-mouth anchor. The
predictor estimates the next displacement increment from position and speed.
Recorded observations guide the predictor, never replace the speech clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from app.animation import emotion
from app.animation.recorded_motion import NATIVE_FPS, TARGET_FPS

ATTENTION = (3, 5)
GLANCE = (0, 4, 9)
TURN = (1, 10, 14)
ARTICULATION = (6, 8, 11, 12, 15)
# Aperture, width, corner height, pucker, funnel and aperture velocity.
LIP_SCALES = np.array([4., 6., 3., .18, .10, 4.], np.float32)
EFFORT = re.compile(r"\b(push(?:ed|ing)? hard|straining|heav(?:e|ing)|with all my strength)\b", re.I)
TENSION = re.compile(r"\b(froze in fear|terrified|startled|panic(?:ked)?|in terror)\b", re.I)

@dataclass(frozen=True)
class Gesture:
    name: str
    mood: str
    expression_tag: str
    clip_id: int
    n_frames25: int
    variant: int


def bounded(x, radius):
    return x * np.minimum(1., radius / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6))


def ramp(t):
    return .5 - .5*np.cos(np.pi*np.clip(t, 0., 1.))


def remove_axes(axes):
    basis, _ = np.linalg.qr(axes)
    return np.eye(20, dtype=np.float32) - basis @ basis.T


@lru_cache(maxsize=128)
def _ease_kernel(length, strength, history, pin_end):
    """Least-squares fit to a sampled path with an acceleration penalty.

    Previous samples are fixed boundary conditions. Using both sides of a
    change within the sampled chunk avoids shifting motion behind speech.
    """
    eye = np.eye(length)
    acceleration = np.diff(eye, n=2, axis=0)
    system = eye + strength * (acceleration.T @ acceleration)
    system[:history] = eye[:history]
    if pin_end:
        system[-1] = eye[-1]
    return np.linalg.solve(system, eye).astype(np.float32)


def ease_motion(samples, strength, previous=None, *, pin_end=False):
    if len(samples) <= 1:
        return samples
    prefix = len(previous) if previous is not None else 0
    path = np.concatenate((previous, samples)) if prefix else samples
    kernel = _ease_kernel(len(path), strength, prefix, pin_end)
    return (kernel[prefix:] @ path).astype(samples.dtype)


class MotionDynamics:
    """Shared model validation, trajectory prediction and pronunciation lookup."""

    def __init__(self, path, data, meta):
        self.cache_path = path
        self.meta = meta
        count = len(meta["clips"])
        if count < 16 or meta["total_frames"] != count*145 or meta["total_clips"] != count:
            raise ValueError("Incomplete performance inventory")
        if [c["id"] for c in meta["clips"]] != list(range(count)):
            raise ValueError("Incorrect take order")
        self.trace = None  # Optional, explicitly enabled by the headless replay only.
        for key, shape in {
            "direction_Q": (512, 20), "portrait_r_s": (512,), "delta_alpha": (count, 145, 20),
            "dynamics": (40, 20), "readout": (20, 15), "mouth": (20, 20),
            "fit_weight": (count, 145), "velocity": (count, 145, 20),
        }.items():
            a = data[key]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid {key}")
            setattr(self, key, a)
        for key, shape in (("geometry", (count, 145, 5)), ("euler_deg", (count, 145, 3)),
                           ("scores", (count, 145, 52)), ("neutral_indices", (count,)),
                           ("blink_avg", (count, 145)), ("smile_avg", (count, 145)),
                           ("brow_up", (count, 145)), ("timestamps", (count, 145))):
            if data[key].shape != shape:
                raise ValueError(f"Invalid {key} shape")
        self.valid = data["valid"]
        self.g = data["geometry"]
        self.pose = data["euler_deg"]
        self.blink = data["blink_avg"]
        self.smile = data["smile_avg"]
        self.brow = data["brow_up"]
        self.down = data["scores"][:, :, list(data["score_names"]).index("browDownLeft")]
        if (self.valid.shape != (count, 145) or self.valid.dtype != bool or self.valid.sum() != meta["total_valid"]
                or not np.allclose(data["timestamps"], np.arange(145)/NATIVE_FPS)
                or not np.allclose(self.direction_Q.T @ self.direction_Q, np.eye(20), atol=1e-5)
                or not np.allclose(self.mouth @ self.readout[:, 5:], 0., atol=1e-5)):
            raise ValueError("Invalid motion basis, mask or clock")
        for a in (self.g, self.pose, self.blink, self.smile, self.brow, self.down):
            if not np.isfinite(a[self.valid]).all():
                raise ValueError("Invalid tracking labels")
        for i, clip in enumerate(meta["clips"]):
            if clip["missing_frame_indices"] != np.flatnonzero(~self.valid[i]).tolist():
                raise ValueError("Tracking gaps differ from the manifest")
        expected = np.ones_like(self.fit_weight)
        expected[[8, 15]] = .5
        expected[meta["excluded"]] = 0.
        if not np.array_equal(self.fit_weight, expected):
            raise ValueError("Incorrect or incomplete frame weights")
        anchors = data["neutral_indices"]
        if (not np.all((anchors >= 0) & (anchors < 145))
                or not self.valid[np.arange(count), anchors].all()
                or np.any(self.g[np.arange(count), anchors, 0] > .5)):
            raise ValueError("Invalid neutral anchors")
        self.enabled = set(np.flatnonzero(self.fit_weight[:, 0]))
        self.safe = self.valid & (abs(self.pose[:, :, 1]) <= self.yaw_limit)
        self.rotations = tuple(c["id"] for c in meta["clips"]
                               if c.get("role") == "rotation" and c["id"] in self.enabled)
        self.no_gap = remove_axes(self.readout[:, :1])
        self.upper = remove_axes(self.readout[:, :8])
        self._prepare_lips(data)
        if not self.enabled.intersection(ATTENTION) or not len(self.examples):
            raise ValueError("Missing listening or speech takes")
        self.segments = self.idle_segment_specs()
        # Reject unusable tracking or corrupted caches at startup instead
        # of retrying failed jobs forever on the idle worker.
        for spec in self.segments:
            if not np.isfinite(self.evaluate_idle_trajectory_512(
                    spec, hub_anchor_512=self.portrait_r_s)).all():
                raise ValueError("Invalid gesture")

    def mouth_subspace_factors(self):
        return self.direction_Q, self.mouth

    def transition_cost(self, seam, clip):
        """Rank the available continuations against the actual painted motion."""
        if seam is None or clip.track is None:
            return 0.
        previous = (seam[0].numpy() - self.portrait_r_s) @ self.direction_Q
        future = (clip.track.at(min(3, len(clip.frames)-1))["seam"][0].numpy()
                  - self.portrait_r_s) @ self.direction_Q
        speed = previous[1]-previous[0]
        forecast = self.predict(previous[1], speed)
        return float(np.linalg.norm(future[0]-previous[1]-forecast) +
                     2*np.linalg.norm(future[1]-future[0]-forecast))

    def predict(self, x, v):
        return np.concatenate((x, v), axis=-1) @ self.dynamics

    def follow(self, goal, start=None, speed=None):
        """Track an intent with a stable, observation-corrected velocity rollout."""
        x = np.zeros(20) if start is None else start
        v = np.zeros(20) if speed is None else speed
        out = np.empty_like(goal)
        for j, target in enumerate(goal):
            forecast = self.predict(x, v)
            v = bounded(.38 * forecast + .62 * (target-x), 2.3)
            x = x + v
            out[j] = x
        return out

    def recovery(self, carry, hub, count, *, intent="neutral"):
        """Approach neutral from the *displayed* pose, with no post-word replay."""
        seam = carry["seam"][0].numpy().astype(float)
        offset = (seam-hub) @ self.direction_Q
        t = np.arange(1, count+1)[:, None]
        goal = offset[-1] * (1-ramp(t/min(count, 15)))
        path = self.follow(goal, offset[-1], bounded(offset[-1]-offset[-2], 1.5))
        path = ease_motion(path, 1.15, offset[-2:], pin_end=True)
        # Preserve residual outside the 20-D basis at the seam too.
        residual = seam[-1]-hub-offset[-1]@self.direction_Q.T
        return (hub + path@self.direction_Q.T + residual*(1-ramp(t/9))).astype(np.float32)

    def _prepare_lips(self, data):
        ok = self.safe.copy()
        ok[list(set(range(len(ok))) - (self.enabled & set(ARTICULATION)))] = False
        ok[:, 0] = False
        ok[:, 1:] &= self.safe[:, :-1]
        ok &= self.g[:, :, 0] >= 1.
        self.sources, self.indices = np.where(ok)
        self.examples = self.delta_alpha[ok]
        self.weights = self.fit_weight[ok]
        names = list(data["score_names"])
        cols = [names.index(name) for name in ("mouthPucker", "mouthFunnel")]
        actual = np.dstack([self.g[:, :, :3], data["scores"][:, :, cols]])
        origin = actual[np.arange(len(ok)), data["neutral_indices"]]
        shape = (actual - origin[:, None])[ok]
        self.rate = (self.g[:, :, 0] - np.roll(self.g[:, :, 0], 1, axis=1))[ok]
        self.signatures = np.column_stack((shape, self.rate)) / LIP_SCALES
        # Calibrate the onset of fast closing from all measured consonant
        # and vowel intervals. Count duplicate recordings once in this statistic.
        takes = sorted((self.enabled & set(ARTICULATION)) - {15})
        speeds = np.diff(self.g[takes, :, 0], axis=1)
        edges = self.valid[takes, 1:] & self.valid[takes, :-1]
        self.closing_speed = float(np.percentile(-speeds[edges], 97.5) * NATIVE_FPS/TARGET_FPS)


def word_times(text, audio, encoder, head, features=None):
    """Force-align known English text using the resident encoder's CTC head.

    Prefer the features already produced by FLOAT. For a transcript too
    dense to fit at 25 Hz, use the same encoder at its native 50 Hz rate.
    """
    import torch
    import torchaudio
    alphabet = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_labels()
    vocab = {letter: index+3 for index, letter in enumerate(alphabet) if index}
    words = list(re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)*", text))
    transcript = "|".join(w.group().upper() for w in words)
    if not transcript:
        return {}
    needed = len(transcript) + sum(a == b for a, b in zip(transcript, transcript[1:]))
    fps = TARGET_FPS
    if features is None or features.size(1) < needed:
        features = encoder(audio[:1], seq_len=None).last_hidden_state
        fps = 50
    if features.size(1) < needed:
        return {}
    w, b = (v.to(features) for v in head)
    probs = torch.nn.functional.linear(features, w, b).float().log_softmax(-1).cpu()
    target = torch.tensor([[vocab[c] for c in transcript]], dtype=torch.int32)
    path, _ = torchaudio.functional.forced_align(probs, target)
    ids = path[0].numpy()
    starts = np.flatnonzero((ids != 0) & (ids != np.r_[-1, ids[:-1]]))
    if len(starts) != len(transcript):
        return {}
    times = {}
    offset = 0
    for word in words:
        end = offset + len(word.group())
        times[word.start()] = int(round(float(np.mean(starts[offset:end])) * TARGET_FPS / fps))
        offset = end+1
    return times


def beats(text, intent):
    """Limit expressive accents to relevant phrases, never trigger on a substring."""
    text = emotion.normalize_apostrophes(text)
    matches = []
    for pattern, tag in ((EFFORT, "effort"), (TENSION, "tension"),
                         (emotion._SAD_RE, "concern"), (emotion._CONCERN_RE, "concern"),
                         (emotion._AMUSED_REPLY_RE, "grin"), (emotion._HAPPY_RE, "smile")):
        for match in pattern.finditer(text):
            if emotion.denied_cue(text, match.start()):
                continue
            if tag in ("grin", "smile") and intent in ("concerned", "empathetic"):
                continue
            if not any(abs(pos-match.start()) < 12 for pos, _ in matches):
                matches.append((match.start(), tag))
    return sorted(matches)


class Articulation:
    """Request-local post-sampling refinement. Never store speaker state on the library."""

    def __init__(self, lib, text, intent, weight, count):
        self.lib = lib
        self.weight = weight
        self.count = count
        self.text = emotion.normalize_apostrophes(text)
        self.cues = beats(text, intent)
        self.accents = np.zeros((count, 20), np.float32)
        self.previous = None
        self.tail = None

    def __call__(self, samples, offset):
        import torch
        m = self.lib
        if samples.shape[0] != 1:
            return samples
        x = (samples[0].detach().float().cpu().numpy()-m.portrait_r_s) @ m.direction_Q
        v = np.diff(x, axis=0, prepend=x[:1] if self.previous is None else self.previous)
        shape = x @ m.readout[:, :5]
        rate = v @ m.readout[:, 0]
        # Score shape and signed velocity. An opening exemplar may not
        # substitute for a closing lip contact (or vice versa).
        query = np.column_stack((shape, rate)) / LIP_SCALES
        distance = cdist(query, m.signatures, metric="sqeuclidean")
        distance[(rate[:, None]*m.rate < 0) & (abs(rate[:, None]) > .35)] = np.inf
        weights = np.exp(-.5*distance)*m.weights
        total = weights.sum(axis=1, keepdims=True)
        target = (weights @ m.examples) / np.maximum(total, 1e-7)
        # Weak prior only on moving open lips. Preserve exact FLOAT samples
        # at closures, and cap the change of aperture in source pixel units.
        gate = ramp((shape[:, :1]-2.)/5.) * np.minimum(total, 1.)
        residual = bounded((target-x) @ m.mouth, 1.5)
        residual = gaussian_filter1d(residual, .65, axis=0) * gate
        correction = residual * (self.articulation_gain*self.weight)
        change = correction @ m.readout[:, :1]
        correction *= np.minimum(1., .60/np.maximum(np.abs(change), 1e-6))
        slots = offset + np.arange(len(x))
        delta, envelope = self._compose(slots, shape, correction, x)
        path = self.ease(x + delta, shape)
        delta = path - x
        self.previous = path[-1:]
        self.tail = path[-2:].copy()
        if m.trace is not None:
            for i in np.unique(m.sources):
                mask = m.sources == i
                influence = weights[:, mask].sum(axis=1) / np.maximum(total[:, 0], 1e-7)
                influence *= np.linalg.norm(correction, axis=1)*envelope
                if influence.max() > 0:
                    j = int(influence.argmax())
                    m.trace.append(dict(clip=int(i), slot=int(slots[j]), tag="lip",
                                        source=int(m.indices[mask][weights[j, mask].argmax()]),
                                        strength=float(influence[j])))
        return samples + torch.as_tensor(delta @ m.direction_Q.T, device=samples.device,
                                         dtype=samples.dtype).unsqueeze(0)
