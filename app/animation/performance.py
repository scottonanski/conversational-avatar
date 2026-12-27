"""Expression-aware live control in KATE's frozen FLOAT motion basis."""
from __future__ import annotations

import re

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from app.animation.emotion import affect_text, declined_positive, normalize_apostrophes
from app.animation.learned_motion import (
    ATTENTION, GLANCE, TURN, Gesture, MotionDynamics, Articulation, bounded, ramp,
    ease_motion, remove_axes, word_times,
)
from app.animation.recorded_motion import NATIVE_FPS, TARGET_FPS

SCHEMA = "kate_performance_v2"
YAW_LIMIT = 9.5


class PerformanceMotion(MotionDynamics):
    """Full-range facial actions, small head turns and learned transitions."""
    yaw_limit = YAW_LIMIT

    def __init__(self, path, data, meta):
        if meta["landmarks"] != 478:
            raise ValueError("Wrong performance landmark schema")
        self.dense, self.facial = data["dense"], data["facial"]
        for x in (self.dense, self.facial):
            if (x.shape != (len(meta["clips"]), 145, 20) or not np.isfinite(x).all()
                    or np.any(x[~data["valid"]])):
                raise ValueError("Invalid dense performance controls")
        # Use the two estimates of the same performance. One comes from RGB
        # and the other from the learned 478-point face-to-code regression.
        self.observed = .65*data["delta_alpha"] + .35*self.dense
        anchors = data["euler_deg"][np.arange(len(meta["clips"])), data["neutral_indices"], 1]
        self.rest_yaw = float(np.median(anchors[data["fit_weight"][:, 0] > 0]))
        readout = data["readout"]
        yaw = remove_axes(np.delete(readout, 6, axis=1)) @ readout[:, 6]
        self.yaw_axis = yaw / max(yaw @ yaw, 1.e-6)
        super().__init__(path, data, meta)
        self.contact = remove_axes(self.readout[:, [0, 3, 4]])
        self.concern = remove_axes(self.readout[:, [0, 3, 4, 9, 10]])
        aperture = self.mouth @ self.readout[:, 0]
        self.close_axis = aperture / max(aperture @ aperture, 1.e-6)
        self.closed_smile = self.peak(2, "smile")

    def turn_correction(self, codes):
        """Ease into the turn limit without changing the predicted speech,
        blink, gaze, brow, roll or nod channels. The tracker is an estimate.
        """
        degrees = self.rest_yaw + codes @ self.readout[:, 6:7]
        excess = np.maximum(0., abs(degrees)-(self.yaw_limit-3.))
        return (np.sign(degrees)*(3.*np.tanh(excess/3.)-excess)) * self.yaw_axis

    def idle_segment_specs(self):
        specs = []
        for i in ATTENTION+GLANCE+TURN+self.rotations:
            if i not in self.enabled:
                continue
            if i in ATTENTION:
                for v, tag in enumerate(("attentive", "warm")):
                    specs.append(Gesture(f"learned_{i:02}_{v}", "listening", tag, i, 93+v*14, v))
            else:
                turns = 2 if i in self.rotations else 1
                for v in range(turns):
                    n = 48 if i in self.rotations else 43+i % 8
                    specs.append(Gesture(f"learned_{i:02}_{v}", "thinking", "thoughtful", i, n, v))
        return specs

    def _rotation(self, spec, t):
        """An actual departure or arrival, with a learned return on the other side.

        Only use a continuous run of visible, frontal observations. Never
        play a turn backwards or connect points across the back of the head.
        """
        i = spec.clip_id
        safe = self.safe[i] & (self.g[i, :, 0] < 2.)
        ids = np.flatnonzero(safe)
        runs = np.split(ids, np.where(np.diff(ids) != 1)[0]+1)
        returning = bool(spec.variant)
        run = runs[-1] if returning else runs[0]
        if len(run) < 3:
            raise ValueError("A rotation needs measured front views at each end")
        phase = t/t[-1]
        amount = ramp(phase/.48)*ramp((1.-phase)/.47)
        progress = ramp((phase-.45)/.55) if returning else ramp(phase/.55)
        curve = PchipInterpolator(run, self.observed[i, run], axis=0)
        # Hold the measured endpoint as a target during the generated
        # half. The predictor supplies a forward approach or release.
        goal = curve(run[0]+progress*(run[-1]-run[0]))
        return goal * amount[:, None]

    def _attention(self, spec, t):
        i = spec.clip_id
        lid = self.g[i, :, 4]
        eyes = np.flatnonzero(self.safe[i] & (lid > 7.) & (self.blink[i] < .32))
        if len(eyes) < 2:
            raise ValueError("No usable listening trajectory")
        base = PchipInterpolator(eyes, self.observed[i, eyes], axis=0)
        span = (t[-1]-t[0])*NATIVE_FPS
        starts = eyes[eyes+span <= eyes[-1]]
        # Select a whole listening phrase. Prefer changes in expression and
        # a low-speed entry and exit, with a different phase for each variant.
        ends = np.rint(starts+span).astype(int)
        speed = np.linalg.norm(self.velocity[i], axis=1)
        variation = np.array([np.std(self.g[i, a:b, 2]) + 2*np.std(self.brow[i, a:b])
                              for a, b in zip(starts, ends)])
        score = variation - .3*(speed[starts]+speed[ends]) - .08*abs(
            starts - (eyes[-1]-span if spec.variant else eyes[0]))
        start = starts[np.argmax(score)]
        at = start + t*NATIVE_FPS
        goal = base(at)
        # Preserve complete lid events but reject the rapid blink clusters
        # in the demonstrations. Preserve their approach and reopening too.
        events = [(a, b) for a, b in zip(eyes, eyes[1:])
                  if 4 <= b-a <= 10 and lid[a:b].min() < 2.]
        used = set()
        for phase in ((.29, .81) if spec.variant else (.52,)):
            target = start + span*phase
            choices = [pair for pair in events if pair not in used]
            if not choices:
                break
            a, b = min(choices, key=lambda p: abs(.5*sum(p)-target) + 2*lid[p[0]:p[1]].min())
            used.add((a, b))
            center = np.clip(.5*(a+b), target-7, target+7)
            q = np.clip((a+b)/2 + (at-center), a, b)
            event = PchipInterpolator(np.arange(a, b+1), self.observed[i, a:b+1], axis=0)
            goal += (event(q)-base(q)) * (1.24 if i == 5 else 1.14)
        if spec.variant and 2 in self.enabled:
            smile = self.facial[2, self.peak(2, "smile")]
            goal += .68*smile*ramp((1-abs(t/t[-1]-.7)/.34)[:, None])
        return goal

    def _orient(self, i, t):
        # A turn ends well before the soft profile views. Never interpolate
        # across lost tracking, excessive yaw or an open mouth.
        safe = self.safe[i] & (self.g[i, :, 0] < 2.)
        yaw = self.pose[i, :, 1]
        if i in TURN:
            target = {1: 7.2, 10: -8.7, 14: 6.5}[i]
            score = -abs(yaw-target) - 4*self.blink[i] - .08*abs(self.pose[i, :, 2])
        elif i == 0:
            score = 10*abs(self.g[i, :, 3]-.47) - self.blink[i]
        elif i == 4:
            score = self.blink[i] - abs(yaw)/20
        else:
            score = -abs(self.pose[i, :, 0]-2.) - self.blink[i]*4
        peak = int(np.argmax(np.where(safe, score, -np.inf)))
        a = b = peak
        while a and safe[a-1]:
            a -= 1
        while b < 144 and safe[b+1]:
            b += 1
        if b <= a:
            raise ValueError("No usable orientation sequence")
        phase = t/t[-1]
        sample = np.interp(phase, [0, .46, 1], [max(peak-17, a), peak, min(peak+21, b)])
        curve = PchipInterpolator(np.arange(a, b+1), self.observed[i, a:b+1], axis=0)(sample)
        weight = ramp(phase/.39) * ramp((1-phase)/.48)
        if i == 4:
            weight = ramp(1.-abs(phase-.46)/.34)
        return curve * weight[:, None] * {0: .94, 4: .74, 9: .84}.get(i, .86)

    def evaluate_idle_trajectory_512(self, spec, *, hub_anchor_512):
        t = np.arange(spec.n_frames25)/TARGET_FPS
        if spec.clip_id in ATTENTION:
            goal = self._attention(spec, t)
            goal *= (ramp(t/.46) * ramp((t[-1]-t)/.46))[:, None]
        elif spec.clip_id in self.rotations:
            goal = self._rotation(spec, t)
        else:
            goal = self._orient(spec.clip_id, t)
        path = ease_motion(self.follow(goal), .42 if spec.clip_id in ATTENTION else 2.)
        path += self.turn_correction(path)
        # Contact is observed directly on the source frames. Projecting out
        # the entire jaw direction also erases cheek and lip-corner movement.
        path *= (ramp(t/.12)*ramp((t[-1]-t)/.16))[:, None]
        return (hub_anchor_512 + path @ self.direction_Q.T).astype(np.float32)

    def peak(self, i, tag):
        gap, _, lift = self.g[i, :, :3].T
        ok = self.safe[i].copy()
        if tag == "smile":
            ok &= gap <= .5
            score = self.smile[i] + lift*.025 - .5*self.blink[i]
        elif tag == "grin":
            score = self.smile[i] + .035*lift - .25*self.blink[i]
        elif tag == "concern":
            ok &= gap <= 1.5
            score = self.brow[i] - .06*lift - .2*self.blink[i]
        elif tag == "curious":
            score = self.brow[i] + .01*self.g[i, :, 4] - .1*abs(lift-4)
        else:
            score = self.down[i]
        return int(np.argmax(np.where(ok, score, -np.inf)))

    def speech(self, text, intent, weight, count):
        return PerformanceSpeech(self, text, intent, weight, count)

    def recovery_frames(self, intent):
        return {"amused": 52, "joyful": 47, "warm": 40, "empathetic": 40}.get(intent, 25)

    @staticmethod
    def recovery_intent(intent, text):
        # A later affirmative clause can carry its own expression.
        last = re.split(r"[.!?;]|\bbut\b", text.rstrip(" .!?"), flags=re.I)[-1]
        return "neutral" if affect_text(last) != normalize_apostrophes(last) else intent

    def recovery(self, carry, hub, count, *, intent="neutral"):
        if intent not in ("amused", "joyful", "warm", "empathetic") or 2 not in self.enabled:
            return super().recovery(carry, hub, count)
        seam = carry["seam"][0].numpy().astype(float)
        x = (seam-hub) @ self.direction_Q
        t = np.arange(1, count+1)
        phase = t/count
        # The end of sound is not the end of an expression. Follow through
        # from the displayed pose, then let cheeks and eyes relax together.
        tag = {"amused": "grin", "joyful": "grin", "warm": "smile",
               "empathetic": "concern"}[intent]
        peak = self.peak(2, tag)
        if tag == "grin":
            levels = [self.closed_smile, peak, min(peak+14, 144)]
            sample = np.interp(phase, [0, .34, 1], levels)
        else:
            sample = np.clip(peak+(phase-.3)*(14 if tag == "concern" else 5), 0, 144)
        codes = PchipInterpolator(np.arange(145), self.observed[2], axis=0)(sample)
        if tag != "grin":
            codes = codes @ self.no_gap
        gain = {"amused": 1., "joyful": .80, "warm": 1., "empathetic": .49}[intent]
        rise, fall = ramp(phase/.24), ramp((1-phase)/.59)
        goal = x[-1]*(1-rise[:, None]) + gain*codes*(rise*fall)[:, None]
        path = self.follow(goal, x[-1], bounded(x[-1]-x[-2], 1.5))
        path = ease_motion(path, 1.25, x[-2:])
        residual = seam[-1]-hub-x[-1]@self.direction_Q.T
        return (hub + (path*ramp((1-phase)/.11)[:, None])@self.direction_Q.T +
                residual*(1-ramp(t/9))[:, None]).astype(np.float32)


class PerformanceSpeech(Articulation):
    """Coordinate phrase-level affect with independently sampled articulation."""
    articulation_gain = .90

    def ease(self, path, shape):
        """Distribute fast lip closures over the approach to a consonant.

        Keep true contacts fixed. Dampen acceleration more on the head,
        brows and cheeks than on the faster syllables. The delivery rate
        and the samples at the ends of prior chunks are immutable.
        """
        m = self.lib
        general = ease_motion(path, 1.15, self.tail)
        speech = ease_motion(path, .24, self.tail)
        out = general + (speech-general) @ m.mouth
        # The mouth projector protects the expression readouts. Reconcile
        # coupling between width, cheek lift and aperture on the gap axis.
        raw = path @ m.readout[:, 0]
        gap = out @ m.readout[:, 0]
        opening = np.maximum(0., shape[:, 0])
        contact = opening <= 2.
        lower = raw - np.minimum(8., .41 * opening)
        upper = raw + np.minimum(5.5, .65*np.maximum(0., opening-3.))
        lower[contact] = upper[contact] = raw[contact]
        gap = np.clip(gap, lower, upper)
        # Move the jaw slightly earlier as it approaches a stop. A short
        # vowel can still exceed the usual closing rate when the next
        # sample must hit its original contact.
        for _ in range(6):
            speed = np.diff(np.maximum(0., gap))
            closing = np.maximum(0., -speed - m.closing_speed)
            opening_fast = np.maximum(0., speed - 1.55*m.closing_speed)
            gap[:-1] += .27*opening_fast - .32*closing
            gap[1:] += .26*closing - .24*opening_fast
            gap = np.clip(gap, lower, upper)
        out += (gap-out @ m.readout[:, 0])[:, None]*m.close_axis
        return out + m.turn_correction(out)

    def __init__(self, lib, text, intent, weight, count):
        super().__init__(lib, text, intent, weight, count)
        self.intent = intent
        self.open_grin = np.zeros_like(self.accents)
        # A punchline, supportive reply or question can be expressive even
        # without naming an emotion. Mark the stressed end of the first clause.
        text = self.text
        words = list(re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)*", text))
        conditional = {"amused": "grin", "empathetic": "concern", "concerned": "concern",
                       "warm": "smile", "curious": "curious", "surprised": "curious"}
        if words and intent == "serious" and not self.cues:
            pos = declined_positive(text)
            self.cues.append((words[-1].start() if pos is None else pos, "concern"))
        elif words and intent in conditional and affect_text(text) == text:
            boundary = next((w for w in words if text[w.end():w.end()+1] in (".", "!", "?")), words[-1])
            if not self.cues or (intent == "amused" and boundary.start() < self.cues[0][0]-9):
                self.cues.insert(0, (boundary.start(), conditional[intent]))

    def align(self, audio, encoder, head, features=None):
        if not self.cues:
            return
        times = word_times(self.text, audio, encoder, head, features) if head is not None else {}
        m = self.lib
        slots = np.arange(self.count)
        active = np.zeros(self.count)
        for pos, tag in self.cues:
            i = {"effort": 7, "tension": 13}.get(tag, 2)
            if i not in m.enabled or pos not in times:
                continue
            center = times[pos]
            peak = m.peak(i, tag)
            t = slots-center
            # Brow and cheek motion starts in anticipation and relaxes after
            # the voiced word. A held smile joins nearby beats in a phrase.
            attack, hold, release = {
                "effort": (9, 2, 10), "tension": (8, 2, 11),
                "grin": (16, 7, 27), "smile": (17, 9, 30),
                "concern": (14, 6, 29), "curious": (13, 4, 17),
            }[tag]
            strength = ramp(1+t/attack) * ramp(1+(hold-t)/release)
            if tag in ("smile", "grin", "concern") and center+hold+release >= self.count-8:
                strength = np.maximum(strength, .52*ramp(1+t/attack))
            if i == 2:
                lo, hi = {"smile": (-7, 2), "grin": (-20, 11),
                          "concern": (-2, 15), "curious": (-3, 7)}[tag]
                source = peak + np.interp(t, [-attack, 0, hold+release], [lo, 0, hi])
                curve = .82*m.facial[i]+.18*m.observed[i]
                motion = PchipInterpolator(np.arange(145), curve, axis=0)(np.clip(source, 0, 144))
                drive = motion @ m.contact
                if tag == "grin":
                    # Keep the cheek lift and eye narrowing across syllables.
                    # Use a real closed smile at bilabial contacts, releasing
                    # into the broader grin only as the sampled lips separate.
                    closed = m.facial[2, m.closed_smile] @ m.contact
                    upper = (motion - closed) @ m.upper
                    base = closed + .25 * upper
                    opened = drive * .78 - base
                    drive = base
                else:
                    opened = np.zeros_like(drive)
                    drive *= {"smile": 1.07, "concern": .53 if self.intent == "serious" else .81,
                              "curious": .52}[tag]
            else:
                source = np.clip(peak + t*NATIVE_FPS/TARGET_FPS, 0, 144)
                motion = PchipInterpolator(np.arange(145), m.facial[i], axis=0)(source)
                # Preserve the brow/eye effort. Do not import the open jaw,
                # head throw or mouth width of a scream into ordinary speech.
                drive = bounded(motion @ m.upper, 3.4 if tag == "tension" else 3.0)
                opened = np.zeros_like(drive)
            # Reapply the constraints *after* prediction. The learned
            # dynamics couple brow, head and jaw in the source performances.
            axes = m.upper if i != 2 else m.contact
            if tag == "concern":
                axes = m.concern
            self.accents += m.follow(drive*strength[:, None]) @ axes
            if tag == "grin":
                self.open_grin += m.follow(opened*strength[:, None]) @ axes
            active += strength
            if m.trace is not None:
                m.trace.append(dict(clip=i, source=peak, tag=tag, slot=center, word=pos))
        divisor = np.maximum(1., active)[:, None]
        self.accents /= divisor
        self.open_grin /= divisor

    def _compose(self, slots, shape, correction, x):
        # The user's weight governs the pronunciation prior. The expression
        # comes from a measured facial displacement at its recorded amplitude.
        gap = shape[:, :1]
        openness = ramp((gap-4.)/6.)
        openness = np.minimum(openness, gaussian_filter1d(openness, 1., axis=0))
        face = self.accents[slots] + self.open_grin[slots]*openness
        # Smile width also opens the *decoded* lips, even with a zero gap
        # in the linear source readout. Account for existing width carried
        # from the preceding chunk. Offset this decoder coupling only along
        # the isolated articulation axis, preserving cheek and brow movement.
        width = np.maximum(0., face @ self.lib.readout[:, 1:2])
        room = np.clip((20.+9.*openness-shape[:, 1:2])/np.maximum(width, 1.), .35, 1.)
        face *= gaussian_filter1d(room, 1., axis=0)
        spread = np.maximum(0., face @ self.lib.readout[:, 1:2])
        face -= spread * (.34-.17*openness) * self.lib.close_axis
        envelope = ramp(slots/6.)
        delta = (correction + bounded(face, 6.)) * envelope[:, None]
        return delta, envelope
