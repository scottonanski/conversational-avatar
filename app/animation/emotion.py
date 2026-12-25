"""Deterministic reply-tone + Google GNM visual-cue emotion conditioning for StatefulFLOAT.

FLOAT's emotion encoder accepts seven discrete labels:
  angry, disgust, fear, happy, neutral, sad, surprise
or "S2E" (audio-only Wav2Vec2 speech emotion classification, which frequently
misclassifies short calm TTS sentences).

This module maps Kate's actual spoken text and the user's live Google GNM
webcam cues (smiling, surprised, concerned, nodding, etc.) to natural, stable
FLOAT expression targets.
"""
from __future__ import annotations

import re

_HAPPY_RE = re.compile(
    r"\b("
    r"glad|happy|great|wonderful|lovely|awesome|fantastic|delight(?:ed|ful)?|"
    r"smile|smiling|laugh(?:ing|ed)?|haha|hehe|cheer(?:s|ful)?|excited|"
    r"proud|love(?:ly|d)?|enjoy(?:ed|ing)?|celebrat(?:e|ing)|welcome|"
    r"good to (?:see|hear)|nice to (?:see|hear|meet)|thank you|thanks|"
    r"bright|warm|wonderfully|fantastic|brilliant|yay"
    r")\b",
    re.IGNORECASE,
)

_SURPRISE_RE = re.compile(
    r"\b("
    r"wow|whoa|really|no way|surpris(?:e|ed|ing|ingly)|unexpected|"
    r"unbelievable|fascinating|incredible|astonish(?:ed|ing)|seriously|"
    r"wait a second|oh!"
    r")\b",
    re.IGNORECASE,
)

_SAD_RE = re.compile(
    r"\b("
    r"sorry|sad|saddened|hurt(?:s|ing)?|painful|heavy|tough|hard time|"
    r"grief|grieving|loss|lost|lonely|alone|exhaust(?:ed|ing)|overwhelm(?:ed|ing)|"
    r"struggl(?:e|ing)|unfortunately|miss(?:ing|ed)?|heartbreak|regret|"
    r"drained|worn out|difficult|rough day|rough week"
    r")\b",
    re.IGNORECASE,
)

_CONCERN_RE = re.compile(
    r"\b("
    r"worried|anxious|anxiety|scared|afraid|nervous|stressed|panic|fear"
    r")\b",
    re.IGNORECASE,
)


def pick_emotion(reply_text: str | None, user_cue: str | None = None, *, mode: str = "tone_gnm") -> str:
    """Return a valid FLOAT emotion label matching reply semantics and live GNM user cues."""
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
    """Summarize a live Google GNM webcam reading into a brief context cue for the LLM."""
    if not snapshot or not snapshot.get("present"):
        return None
    cue = (snapshot.get("cue") or "").strip().lower()
    if not cue or cue in ("attentive", "neutral", "away"):
        return None
    phrases = {
        "smiling": "smiling warmly",
        "surprised": "looking surprised or intrigued",
        "concerned": "looking tense, furrowed, or concerned",
        "nodding": "nodding along in agreement",
        "shaking head": "shaking their head",
        "looking away": "glancing away thoughtfully",
    }
    return phrases.get(cue)
