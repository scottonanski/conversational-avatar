"""Utterance detection on the persistent microphone capture stream."""
from collections import deque

import numpy as np


class VoiceActivity:
    """Streaming Silero VAD with bounded pre-roll and utterance length."""

    samples = 512
    end_blocks = 14
    onset_grace = 3

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros_like(self._h)
        self._context = np.zeros(64, np.float32)
        self._pending = np.empty(0, np.float32)
        self._pre_roll = deque(maxlen=8)
        self._utterance = []
        self._voice = self._quiet = 0
        self._end_after = self.end_blocks

    @property
    def provisional(self):
        return bool(self._utterance)

    def feed(self, pcm):
        pending = np.concatenate((self._pending, pcm))
        offset = 0
        while offset + self.samples <= len(pending):
            block = pending[offset:offset + self.samples]
            offset += self.samples
            model_input = np.concatenate((self._context, block))[None, :]
            score, self._h, self._c = self.session.run(
                None, {"input": model_input, "h": self._h, "c": self._c})
            self._context = block[-64:]
            probability = float(score.item())
            if not self._utterance:
                self._pre_roll.append(block)
                self._voice = self._voice + 1 if probability >= 0.6 else 0
                if self._voice >= 3:
                    self._utterance = list(self._pre_roll)
            else:
                self._utterance.append(block)
                self._quiet = self._quiet + 1 if probability < 0.35 else 0
                if self._quiet == self.end_blocks:
                    # A new word can already be audible a block before the
                    # recurrent detector confirms it. Compare with the
                    # preceding quiet floor and allow one onset window only
                    # when the signal is rising. Steady silence costs nothing.
                    floor = np.median(np.mean(np.square(self._utterance[-9:-2]), axis=1))
                    rising = np.mean(block * block) > max(.0005**2, 4. * floor)
                    self._end_after = self.end_blocks + (self.onset_grace if rising else 0)
                if self._quiet >= self._end_after or len(self._utterance) >= 469:
                    # Retain 96 ms of trailing quiet for the transcription input.
                    trim = max(0, self._quiet - 3)
                    utterance = self._utterance[:-trim] if trim else self._utterance
                    self.reset()
                    return np.concatenate(utterance)
        self._pending = pending[offset:].copy()
        return None
