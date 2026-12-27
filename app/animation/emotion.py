"""Continuous emotional conditioning and Google GNM contextual interpretation for StatefulFLOAT.

FLOAT's emotion encoder uses 7 ordered emotion classes trained on soft softmax probabilities:
  0: angry, 1: disgust, 2: fear, 3: happy, 4: neutral, 5: sad, 6: surprise

Supplying calibrated soft probability distributions (instead of harsh 100% one-hot labels)
with temporal inertia across sentences and per-frame transitions inside StatefulFLOAT avoids
abrupt expression resets, exaggerated grins, and inappropriate mirroring.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time

EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
_IDX = {name: i for i, name in enumerate(EMOTION_LABELS)}

# Relaxed, subtly warm resting presence (avoids deadpan staring while staying genuinely calm).
CALM_BASELINE = (0.0, 0.0, 0.0, 0.08, 0.92, 0.0, 0.0)

_HAPPY_RE = re.compile(
    r"\b("
    r"glad|happy|great|wonderful|lovely|awesome|fantastic|delight(?:ed|ful)?|"
    r"smile|smiling|laugh(?:ing|ed)?|chuckle|giggle|grin|haha|hehe|cheer(?:s|ful)?|excited|"
    r"proud|love(?:ly|d)?|enjoy(?:ed|ing)?|celebrat(?:e|ing)|welcome|"
    r"good to (?:see|hear)|nice to (?:see|hear|meet)|thank you|thanks|"
    r"bright|warm|wonderfully|brilliant|yay|cozy|fun|pleasure|amazing|playful|amusing"
    r")\b",
    re.IGNORECASE,
)

_HUMOR_USER_RE = re.compile(
    r"\b("
    r"joke|jokes|funny|pun|puns|riddle|riddles|humor|humour|"
    r"make me laugh|something funny|amuse|comedy|comedian|lighten up|cheer me up"
    r")\b",
    re.IGNORECASE,
)

_AMUSED_REPLY_RE = re.compile(
    r"\b("
    r"chuckle|giggle|grin|smirk|pun|punchline|joke|hilarious|funny|"
    r"amusing|witty|kidding|teasing|haha|hehe|silly|playful|"
    r"laugh(?:ed|ing)?|made you smile|couldn'?t resist"
    r")\b",
    re.IGNORECASE,
)

_SUPPORTIVE_RE = re.compile(
    r"\b("
    r"take a (?:deep )?breath|take (?:it|things) slow|right here|here (?:with|for) you|"
    r"we(?:'ve| have)? got this|one (?:step|piece) at a time|no rush|pace yourself|"
    r"gentle|steady|grounded|safe|comfort(?:able)?|breathe"
    r")\b",
    re.IGNORECASE,
)

_SURPRISE_RE = re.compile(
    r"\b("
    r"wow|whoa|really|no way|surpris(?:e|ed|ing|ingly)|unexpected|"
    r"unbelievable|fascinating|incredible|astonish(?:ed|ing)|seriously|"
    r"wait a second|oh!|curious|intriguing|interesting"
    r")\b",
    re.IGNORECASE,
)

_SAD_RE = re.compile(
    r"\b("
    r"sorry|sad|saddened|hurt(?:s|ing)?|painful|heavy|tough|hard time|"
    r"grief|grieving|loss|lost|lonely|alone|exhaust(?:ed|ing)|overwhelm(?:ed|ing)|"
    r"struggl(?:e|ing)|unfortunately|miss(?:ing|ed)?|heartbreak|regret|"
    r"drained|worn out|difficult|rough (?:day|week|morning|night)|bad day|"
    r"burned out|burnt out|tired|upset|frustrat(?:ed|ing)"
    r")\b",
    re.IGNORECASE,
)

_CONCERN_RE = re.compile(
    r"\b("
    r"worried|worry|anxious|anxiety|scared|afraid|nervous|stressed|stress|panic|fear|tense"
    r")\b",
    re.IGNORECASE,
)

# Keep character offsets stable for the speech aligner. Scope denials to
# the next cue, without crossing punctuation, a subject change or "but".
_DENIAL = re.compile(
    r"\b(?:not|never|no|nothing|don't|isn't|wasn't|didn't|aren't|weren't|stop|quit|without)"
    r"(?:\s+(?:really|very|at all|a|the|any|another|more|quite|exactly|that|even|particularly|"
    r"want|need|to|hear|tell|telling|making|me|reason|for|going|be|feel|so|too|being)){0,5}\s+$",
    re.I,
)
_CUE_PATTERNS = (_HAPPY_RE, _AMUSED_REPLY_RE, _HUMOR_USER_RE, _CONCERN_RE, _SAD_RE, _SURPRISE_RE)


def normalize_apostrophes(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'")


def denied_cue(text: str, start: int) -> bool:
    denial = _DENIAL.search(text, 0, start)
    if denial and denial.group().lower().startswith("stop"):
        return not re.search(r"\b(?:can't|couldn't|cannot|could not)\s+$", text[:denial.start()], re.I)
    return bool(denial)


def affect_text(text: str) -> str:
    """Mask denied expressions for both tone and word-level facial accents."""
    original = normalize_apostrophes(text)
    result = list(original)
    for pattern in _CUE_PATTERNS:
        for match in pattern.finditer(original):
            if denied_cue(original, match.start()):
                result[match.start():match.end()] = " " * len(match.group())
    return "".join(result)


def declined_positive(text: str) -> int | None:
    """Locate rejected humour or warmth, keeping the original word index."""
    text = normalize_apostrophes(text)
    return next((m.start() for pattern in (_HUMOR_USER_RE, _AMUSED_REPLY_RE, _HAPPY_RE)
                 for m in pattern.finditer(text) if denied_cue(text, m.start())), None)


def _normalize(weights: list[float]) -> tuple[float, ...]:
    clipped = [max(0.0, float(v)) for v in weights]
    total = sum(clipped)
    if total <= 1e-8:
        return CALM_BASELINE
    return tuple(v / total for v in clipped)


def _blend(a: tuple[float, ...], b: tuple[float, ...], alpha: float) -> tuple[float, ...]:
    t = max(0.0, min(1.0, float(alpha)))
    return _normalize([(1.0 - t) * x + t * y for x, y in zip(a, b)])


def _vec(**kwargs: float) -> tuple[float, ...]:
    w = [0.0] * len(EMOTION_LABELS)
    for k, v in kwargs.items():
        if k in _IDX:
            w[_IDX[k]] = max(0.0, float(v))
    return _normalize(w)


def _summarize_vector(vec: tuple[float, ...]) -> str:
    ranked = sorted(zip(EMOTION_LABELS, vec), key=lambda kv: kv[1], reverse=True)
    top_name, top_val = ranked[0]
    if top_name == "neutral" and len(ranked) > 1 and ranked[1][1] >= 0.16:
        return f"subtle_{ranked[1][0]}({ranked[1][1]:.2f})"
    if top_name == "neutral":
        return "calm"
    return f"{top_name}({top_val:.2f})"


@dataclass(frozen=True)
class EmotionPlan:
    """Calibrated continuous emotion target + prior state for smooth per-frame ramping."""

    vector: tuple[float, ...]
    prev_vector: tuple[float, ...]
    e_cfg_scale: float
    label: str
    mode: str = "tone_gnm"
    intent: str = "calm"
    post_speech_intent: str = "neutral"

    def as_float_input(self):
        """Return the value to pass as `emo` to StatefulFLOAT (string for S2E/neutral, tensor otherwise)."""
        if self.mode == "s2e":
            return "S2E"
        if self.mode == "neutral":
            return "neutral"
        import torch

        return torch.tensor(self.vector, dtype=torch.float32)

    def prev_as_tensor(self):
        if self.mode in ("s2e", "neutral"):
            return None
        import torch

        return torch.tensor(self.prev_vector, dtype=torch.float32)


class EmotionController:
    """Maintains smooth, context-aware emotional continuity across sentences and turns.

    Treats GNM facial cues strictly as weak contextual evidence rather than proof of the
    user's emotional state — preventing inappropriate mirroring when spoken context is heavy.
    """

    def __init__(self, *, inertia: float = 0.34, decay_half_life_s: float = 16.0) -> None:
        self.inertia = max(0.0, min(0.8, float(inertia)))
        self.decay_half_life_s = max(1.0, float(decay_half_life_s))
        self._state: tuple[float, ...] = CALM_BASELINE
        self._last_ts: float = time.monotonic()

    @property
    def state(self) -> tuple[float, ...]:
        return self._state

    def reset(self) -> None:
        self._state = CALM_BASELINE
        self._last_ts = time.monotonic()

    def _decayed_state(self, now: float) -> tuple[float, ...]:
        dt = max(0.0, now - self._last_ts)
        if dt < 6.0:
            return self._state
        keep = math.pow(0.5, (dt - 6.0) / self.decay_half_life_s)
        return _blend(CALM_BASELINE, self._state, keep)

    def plan_speech(
        self,
        reply_text: str | None,
        *,
        user_text: str | None = None,
        user_cue: str | None = None,
        mode: str = "tone_gnm",
        base_e_cfg: float = 1.15,
        now: float | None = None,
    ) -> EmotionPlan:
        """Compute a calibrated soft emotion plan with smooth carry from prior state."""
        norm_mode = (mode or "tone_gnm").lower()
        t_now = time.monotonic() if now is None else float(now)
        prev = self._decayed_state(t_now)

        if norm_mode == "s2e":
            return EmotionPlan(CALM_BASELINE, prev, float(base_e_cfg), "S2E", mode="s2e")
        if norm_mode == "neutral":
            self._state = CALM_BASELINE
            self._last_ts = t_now
            return EmotionPlan(CALM_BASELINE, prev, 0.9, "neutral", mode="neutral")

        reply = (reply_text or "").strip()
        user = (user_text or "").strip()
        if not reply:
            self._state = _blend(prev, CALM_BASELINE, 0.5)
            self._last_ts = t_now
            return EmotionPlan(self._state, prev, 0.9, "calm", mode=norm_mode)

        declines = declined_positive(reply) is not None or declined_positive(user) is not None
        reply = affect_text(reply)
        user = affect_text(user)
        r_happy = len(_HAPPY_RE.findall(reply))
        r_support = len(_SUPPORTIVE_RE.findall(reply))
        r_sad = len(_SAD_RE.findall(reply))
        r_concern = len(_CONCERN_RE.findall(reply))
        r_surprise = len(_SURPRISE_RE.findall(reply))
        r_amused = len(_AMUSED_REPLY_RE.findall(reply))

        u_sad = len(_SAD_RE.findall(user))
        u_concern = len(_CONCERN_RE.findall(user))
        u_humor = len(_HUMOR_USER_RE.findall(user))

        if "!" in reply and r_happy > 0:
            r_happy += 1
        if "?" in reply and r_surprise > 0:
            r_surprise += 1

        heavy_context = (r_sad >= 1) or (r_concern >= 1) or (u_sad >= 1) or (u_concern >= 1)
        serious = declines and not (r_happy or r_amused or u_humor or heavy_context)
        amused_context = (not heavy_context) and ((u_humor >= 1) or (r_amused >= 1))

        # Build calibrated target distribution (never harsh 100% one-hot).
        e_cfg = float(base_e_cfg)
        intent = "calm"
        post_speech_intent = "neutral"
        if serious:
            # When the interlocutor asks for the joking to stop, the last
            # laugh must not persist through the acknowledgement. Keep
            # the visible transition but shorten its emotional carry.
            target = _vec(neutral=.84, sad=.16)
            prev = _blend(target, prev, .30)
            intent = "serious"
            e_cfg = min(1.05, base_e_cfg)
        elif r_sad >= 1 and r_sad >= r_happy:
            intensity = min(0.62, 0.42 + 0.10 * (r_sad - 1))
            target = _vec(sad=intensity, neutral=1.0 - intensity)
            e_cfg = min(1.20, max(0.95, base_e_cfg * 0.95))
            intent = "empathetic"
            post_speech_intent = "empathetic"
        elif r_concern >= 1 and r_happy == 0:
            intensity = min(0.55, 0.34 + 0.10 * r_concern)
            target = _vec(sad=intensity * 0.75, fear=intensity * 0.25, neutral=1.0 - intensity)
            e_cfg = min(1.15, max(0.92, base_e_cfg * 0.92))
            intent = "concerned"
            post_speech_intent = "empathetic"
        elif heavy_context and (r_support >= 1 or (r_happy and (u_concern or u_sad))):
            # Grounded, gentle encouragement after a heavy user disclosure: soft warmth, not big grin.
            target = _vec(happy=0.26, sad=0.14, neutral=0.60)
            e_cfg = min(1.10, max(0.90, base_e_cfg * 0.90))
            intent = "empathetic"
            post_speech_intent = "empathetic"
        elif r_surprise >= 1 and r_surprise > r_happy:
            intensity = min(0.56, 0.38 + 0.09 * (r_surprise - 1))
            warm = 0.12 if not heavy_context else 0.0
            target = _vec(surprise=intensity, happy=warm, neutral=max(0.25, 1.0 - intensity - warm))
            e_cfg = min(1.22, max(1.00, base_e_cfg))
            intent = "surprised"
            post_speech_intent = "warm" if (not heavy_context and warm > 0) else "neutral"
        elif amused_context:
            # Playful / humorous delivery: keep a hint of amusement through setup and punchline,
            # and signal a gentle warm smile right after the last word.
            if "?" in reply and r_amused == 0 and r_happy == 0:
                target = _vec(happy=0.30, surprise=0.08, neutral=0.62)
                e_cfg = min(1.12, max(0.95, base_e_cfg * 0.94))
            else:
                intensity = min(0.54, 0.38 + 0.07 * max(r_amused, r_happy))
                target = _vec(happy=intensity, neutral=1.0 - intensity)
                e_cfg = min(1.18, max(0.98, base_e_cfg * 0.98))
            intent = "amused"
            post_speech_intent = "amused"
        elif r_happy >= 1:
            cap = 0.42 if heavy_context else 0.68
            intensity = min(cap, 0.42 + 0.11 * (r_happy - 1))
            target = _vec(happy=intensity, neutral=1.0 - intensity)
            e_cfg = min(1.22, max(0.95, base_e_cfg))
            intent = "warm"
            if heavy_context:
                post_speech_intent = "neutral"
            elif r_happy >= 2 and intensity >= 0.50:
                post_speech_intent = "joyful"
            elif intensity >= 0.40:
                post_speech_intent = "warm"
            else:
                post_speech_intent = "neutral"
        elif "?" in reply:
            # Conversational curiosity: subtle brow engagement without caricature.
            target = _vec(surprise=0.18, happy=0.10 if not heavy_context else 0.0, neutral=0.72 if not heavy_context else 0.82)
            e_cfg = min(1.05, max(0.88, base_e_cfg * 0.88))
            intent = "curious"
        elif heavy_context:
            # User shared something heavy and Kate's reply is calm/reflective: attentive empathy.
            target = _vec(sad=0.22, neutral=0.78)
            e_cfg = min(1.05, max(0.88, base_e_cfg * 0.88))
            intent = "empathetic"
            post_speech_intent = "empathetic"
        else:
            target = _vec(happy=0.14, neutral=0.86)
            e_cfg = min(1.00, max(0.85, base_e_cfg * 0.85))

        # Apply fresh GNM facial cue strictly as weak contextual evidence (never blind mirroring).
        cue = (user_cue or "").strip().lower()
        if cue == "smiling" and not heavy_context and not serious:
            target = _blend(target, _vec(happy=0.52, neutral=0.48), 0.24)
        elif cue == "surprised" and not heavy_context:
            target = _blend(target, _vec(surprise=0.48, neutral=0.52), 0.20)
        elif cue == "concerned" and r_happy < 2:
            target = _blend(target, _vec(sad=0.32, neutral=0.68), 0.22)
        elif cue == "nodding" and not heavy_context:
            target = _blend(target, _vec(happy=0.34, neutral=0.66), 0.16)

        # Blend smoothly with prior emotional state for organic continuity across sentences.
        smoothed = _blend(target, prev, self.inertia)
        self._state = smoothed
        self._last_ts = t_now
        return EmotionPlan(
            vector=smoothed,
            prev_vector=prev,
            e_cfg_scale=round(e_cfg, 2),
            label=_summarize_vector(smoothed),
            mode=norm_mode,
            intent=intent,
            post_speech_intent=post_speech_intent,
        )


def pick_emotion(reply_text: str | None, user_cue: str | None = None, *, mode: str = "tone_gnm") -> str:
    """Return a valid discrete FLOAT emotion label matching reply semantics and live GNM user cues."""
    mode = (mode or "tone_gnm").lower()
    if mode == "s2e":
        return "S2E"
    if mode == "neutral":
        return "neutral"

    text = (reply_text or "").strip()
    if not text:
        return "neutral"

    happy_hits = len(_HAPPY_RE.findall(text))
    sad_hits = len(_SAD_RE.findall(text))
    surprise_hits = len(_SURPRISE_RE.findall(text))
    concern_hits = len(_CONCERN_RE.findall(text))

    # Exclamation paired with warmth boosts happy; question paired with surprise boosts surprise.
    if "!" in text and happy_hits > 0:
        happy_hits += 1
    if "?" in text and surprise_hits > 0:
        surprise_hits += 1

    # Prioritize explicit empathy/sadness when addressing heavy topics so Kate never grins inappropriately.
    if sad_hits >= 1 and sad_hits >= happy_hits:
        return "sad"
    if concern_hits >= 2 and happy_hits == 0:
        return "sad"
    if surprise_hits >= 1 and surprise_hits > happy_hits:
        return "surprise"
    if happy_hits >= 1:
        return "happy"

    # When the spoken clause itself is calm/neutral, gently mirror salient live GNM webcam cues.
    cue = (user_cue or "").strip().lower()
    if cue == "smiling":
        return "happy"
    if cue == "surprised":
        return "surprise"
    return "neutral"


def describe_visual_cue_for_llm(snapshot: dict | None) -> str | None:
    """Summarize a live Google GNM webcam reading into a neutral, tentative motion cue for the LLM."""
    if not snapshot or not snapshot.get("present"):
        return None
    cue = (snapshot.get("cue") or "").strip().lower()
    if not cue or cue in ("attentive", "neutral", "away"):
        return None
    phrases = {
        "smiling": "a smile-like upward mouth expression",
        "surprised": "raised eyebrows",
        "concerned": "furrowed brows",
        "nodding": "a nodding head motion",
        "shaking head": "a side-to-side head motion",
        "looking away": "head turned away from the camera",
    }
    return phrases.get(cue)


def format_visual_prompt_note(
    *,
    image_attached: bool = False,
    visual_cue: str | None = None,
    visual_status: str | None = None,
) -> str:
    """Build a neutral, tentative camera note distinguishing image, tracker-only, stale/absent, or no camera."""
    cue = (visual_cue or "").strip()
    if image_attached:
        note = (
            "[Camera: a fresh webcam image is attached to this turn. "
            "Describe only what is actually visible if asked or relevant."
        )
        if cue:
            note += (
                f" Face tracker also detected {cue} (tentative motion reading only; "
                "do not infer agreement, intent, or mood from tracking alone)."
            )
        return note + "]"
    if cue:
        return (
            "[Camera tracker only: no webcam image is attached, so you cannot see the person or room. "
            f"Face tracker detected {cue} (tentative motion reading only; do not assume agreement or "
            "mood, and do not interrupt the topic to comment on body language).]"
        )
    status = (visual_status or "").strip().lower()
    if status == "stale":
        return "[Camera: the webcam feed is currently stale, so no current image is attached. Do not claim you can see the person or room.]"
    if status in ("unavailable", "absent", "no_image"):
        return "[Camera: no current webcam image is attached. Do not claim you can see the person or room.]"
    return ""


def build_turn_visual_context(vision, *, send_image: bool = True) -> dict:
    """Collect grounded camera state for one turn without inferring attention or visual access."""
    if vision is None or not getattr(vision, "enabled", True):
        return {
            "user_cue": None,
            "visual_cue": None,
            "visual_image_path": None,
            "visual_image_b64": None,
            "visual_status": None,
            "visual_perception": None,
        }

    snap = vision.snapshot()
    user_cue = snap.get("cue") if snap and snap.get("present") else None
    cue_desc = describe_visual_cue_for_llm(snap)
    image_path = vision.latest_image_path() if send_image else None
    image_b64 = vision.latest_image_b64() if send_image else None

    if image_b64:
        visual_status = "image"
    elif cue_desc:
        visual_status = "cue_only"
    else:
        raw_state = (vision.status_text() or "").strip().lower()
        if "stalled" in raw_state or "stale" in raw_state:
            visual_status = "stale"
        elif any(tok in raw_state for tok in ("no-cam", "error", "no-venv", "off", "stopped", "missing")):
            visual_status = "unavailable"
        elif not snap or not snap.get("present"):
            visual_status = "absent"
        else:
            visual_status = "no_image"

    perception = None
    if image_b64 or cue_desc:
        summary = (
            f"webcam image attached; tracker detected {cue_desc}"
            if (image_b64 and cue_desc)
            else ("webcam image attached" if image_b64 else f"tracker only (no image sent): {cue_desc}")
        )
        perception = {
            **(snap or {}),
            "cue": cue_desc or (snap.get("cue") if (snap and snap.get("present") and cue_desc) else None),
            "has_image": bool(image_b64),
            "summary": summary,
            "source": "google_gnm_v4",
        }
        if perception.get("cue") is None:
            perception.pop("cue", None)

    return {
        "user_cue": user_cue,
        "visual_cue": cue_desc,
        "visual_image_path": image_path,
        "visual_image_b64": image_b64,
        "visual_status": visual_status,
        "visual_perception": perception,
    }
