"""Verify the installed Wav2Vec2 checkpoints before replacing known load warnings."""

import ast
from contextlib import contextmanager
import logging
from pathlib import Path
import threading
from zipfile import is_zipfile

import torch
from safetensors import safe_open


CONV = "wav2vec2.encoder.pos_conv_embed.conv."
LEGACY_KEYS = (CONV + "weight_g", CONV + "weight_v")
PARAMETER_KEYS = {CONV + f"parametrizations.weight.original{index}" for index in (0, 1)}


def _verify_position_conv(label, encoder, source):
    if encoder is None or encoder.training:
        return False

    directory = Path(source)
    safetensors = directory / "model.safetensors"
    binary = directory / "pytorch_model.bin"
    if safetensors.is_file():
        with safe_open(safetensors, framework="pt", device="cpu") as checkpoint:
            if not set(LEGACY_KEYS).issubset(checkpoint.keys()):
                return False
            expected = [checkpoint.get_tensor(key) for key in LEGACY_KEYS]
    elif binary.is_file():
        checkpoint = torch.load(binary, map_location="cpu", weights_only=True, mmap=is_zipfile(binary))
        if not set(LEGACY_KEYS).issubset(checkpoint):
            return False
        expected = [checkpoint[key] for key in LEGACY_KEYS]
    else:
        return False

    conv = encoder.encoder.pos_conv_embed.conv
    parametrizations = getattr(conv, "parametrizations", None)
    if parametrizations is None:
        return False
    weights = parametrizations.weight
    for key, actual, source_tensor in zip(LEGACY_KEYS, (weights.original0, weights.original1), expected):
        actual = actual.detach().cpu()
        if (actual.numel() != source_tensor.numel() or actual.dtype != source_tensor.dtype
                or not torch.equal(actual, source_tensor.reshape(actual.shape))):
            raise RuntimeError(f"{label} encoder differs from its checkpoint at {key}")
    print(f"[K.A.T.E.] {label} encoder positional weights verified.", flush=True)
    return True


@contextmanager
def verify_encoder_startup(opt):
    """Defer only known warnings on this thread and replay them unless verified."""
    logger = logging.getLogger("transformers.modeling_utils")
    thread = threading.get_ident()
    checks = {
        "Audio": (opt.wav2vec_model_path, "Wav2VecModel",
                  {"lm_head.weight", "lm_head.bias"}, {"wav2vec2.masked_spec_embed"}),
        "Emotion": (opt.audio2emotion_path, "Wav2Vec2ForSpeechClassification", set(), set()),
    }
    known = {}
    for label, (path, model, unused, missing) in checks.items():
        known[f"Some weights of the model checkpoint at {path} were not used when initializing {model}"] = (
            label, set(LEGACY_KEYS) | unused,
        )
        known[f"Some weights of {model} were not initialized from the model checkpoint at {path} and are newly initialized"] = (
            label, PARAMETER_KEYS | missing,
        )

    pending = []
    verified = set()

    def defer_known_warning(record):
        if record.thread == thread and record.levelno == logging.WARNING:
            prefix, separator, keys = record.getMessage().split("\n", 1)[0].partition(": [")
            if separator and prefix in known:
                label, allowed = known[prefix]
                try:
                    reported = ast.literal_eval("[" + keys)
                    if isinstance(reported, list) and set(reported) <= allowed:
                        pending.append((label, record))
                        return False
                except (SyntaxError, ValueError, TypeError):
                    pass
        return True

    def verify(model):
        emotion = model.emotion_encoder.wav2vec2_for_emotion
        encoders = {"Audio": model.audio_encoder.wav2vec2,
                    "Emotion": None if emotion is None else emotion.wav2vec2}
        for label, encoder in encoders.items():
            # The audio inference call supplies no explicit mask. In eval mode
            # Transformers also skips the training-only SpecAugment mask.
            if _verify_position_conv(label, encoder, checks[label][0]):
                verified.add(label)

    logger.addFilter(defer_known_warning)
    try:
        yield verify
    finally:
        logger.removeFilter(defer_known_warning)
        for label, record in pending:
            if label not in verified:
                logger.handle(record)
