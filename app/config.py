"""Read and validate settings relative to the application installation."""
from functools import lru_cache
import math
from pathlib import Path
from urllib.parse import urlsplit

import tomli

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "config/settings.toml"

# Each entry states the supported values or an inclusive numeric range.
SCHEMA = {
    "conversation": {"backend": ("ollama", "pmm", "echo", "openai_compat")},
    "ollama": {"model": str, "url": "url", "context_size": (1, 1048576),
               "gpu_layers": (-1, 1024), "cpu_threads": (1, 1024),
               "max_reply_tokens": (1, 1048576), "temperature": (0.0, 2.0)},
    "pmm": {"model": str, "ollama_url": "url"},
    "speech_recognition": {"model": str, "device": ("cpu", "cuda"),
                           "precision": ("int8", "float32", "float16", "int8_float32", "int8_float16")},
    "voice": {"voice": str, "language": str, "cpu_threads": (1, 1024)},
    "animation": {"portrait": str, "sampling_steps": (1, 1000)},
    "audio": {"hands_free": bool, "echo_cancellation": bool},
}


def valid(value, rule):
    if rule is bool:
        return type(value) is bool
    if rule is str:
        return isinstance(value, str) and bool(value.strip())
    if rule == "url":
        if not isinstance(value, str):
            return False
        try:
            url = urlsplit(value)
            return url.scheme in ("http", "https") and bool(url.hostname) and not url.query and not url.fragment
        except ValueError:
            return False
    if isinstance(rule[0], str):
        return value in rule
    if isinstance(rule[0], int):
        return type(value) is int and rule[0] <= value <= rule[1]
    return type(value) in (int, float) and rule[0] <= value <= rule[1] and math.isfinite(value)


def load_settings(path=SETTINGS_PATH):
    try:
        with path.open("rb") as stream:
            config = tomli.load(stream)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    for section, fields in SCHEMA.items():
        values = config.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"{path}: missing [{section}] table")
        for field, rule in fields.items():
            if field not in values or not valid(values[field], rule):
                expected = rule.__name__ if isinstance(rule, type) else rule
                raise ValueError(f"{path}: [{section}].{field} expects {expected}")
        unknown = set(values) - fields.keys()
        if unknown:
            raise ValueError(f"{path}: unknown [{section}] settings {', '.join(sorted(unknown))}")
    if unknown := set(config) - SCHEMA.keys():
        raise ValueError(f"{path}: unknown tables {', '.join(sorted(unknown))}")
    return config


@lru_cache(maxsize=1)
def settings():
    return load_settings()
