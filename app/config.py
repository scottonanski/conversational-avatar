"""Read and validate settings relative to the application installation."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

import tomli

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "config/settings.toml"

# Each entry states the supported values or an inclusive numeric range.
SCHEMA = {
    "conversation": {"backend": ("ollama", "gemini", "pmm", "echo", "openai_compat")},
    "gemini": {"model": str},
    "openai_compat": {},
    "ollama": {"model": str, "url": "url", "context_size": (1, 1048576),
               "gpu_layers": (-1, 1024), "cpu_threads": (1, 1024),
               "max_reply_tokens": (1, 1048576), "temperature": (0.0, 2.0)},
    "pmm": {"model": str, "ollama_url": "url"},
    "speech_recognition": {"model": str},
    "voice": {"voice": str, "language": str, "cpu_threads": (1, 1024)},
    "animation": {"portrait": str, "sampling_steps": (1, 1000)},
    "audio": {"hands_free": bool, "echo_cancellation": bool},
}

# Omitted generation options retain the Gemini model's provider defaults.
OPTIONAL = {"gemini": {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0),
                       "top_k": (1, 1000000), "max_output_tokens": (1, 1048576)},
            "speech_recognition": {"device": ("cpu", "cuda"), "precision": ("int8", "float32", "float16", "int8_float32", "int8_float16")},
            "animation": {"use_fp16": bool, "a_cfg_scale": (0.5, 10.0), "e_cfg_scale": (0.0, 10.0),
                          "emotion_mode": ("tone_gnm", "s2e", "neutral"), "cached_idle": bool,
                          "recorded_motion": bool, "recorded_motion_cache": str,
                          "recorded_motion_speech": bool, "recorded_motion_speech_weight": (0.0, 1.0)},
            "audio": {"microphone_source": str, "speaker_sink": str},
            "openai_compat": {"url": "url", "model": str,
                              "max_reply_tokens": (1, 1048576), "temperature": (0.0, 2.0)}}

OPTIONAL_TABLES = {
    "vision": {"enabled": bool, "send_image": bool, "show_preview": bool,
               "preview_fps": (1, 60), "camera_index": (0, 16), "gnm_python": str, "fps": (1, 30)},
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
        for field, rule in OPTIONAL.get(section, {}).items():
            if field in values and not valid(values[field], rule):
                raise ValueError(f"{path}: [{section}].{field} expects {rule}")
        unknown = set(values) - fields.keys() - OPTIONAL.get(section, {}).keys()
        if unknown:
            raise ValueError(f"{path}: unknown [{section}] settings {', '.join(sorted(unknown))}")
    for section, opt_fields in OPTIONAL_TABLES.items():
        if section not in config:
            continue
        values = config[section]
        if not isinstance(values, dict):
            raise ValueError(f"{path}: [{section}] must be a table")
        for field, rule in opt_fields.items():
            if field in values and not valid(values[field], rule):
                raise ValueError(f"{path}: [{section}].{field} expects {rule}")
        unknown = set(values) - opt_fields.keys()
        if unknown:
            raise ValueError(f"{path}: unknown [{section}] settings {', '.join(sorted(unknown))}")
    if unknown := set(config) - SCHEMA.keys() - OPTIONAL_TABLES.keys():
        raise ValueError(f"{path}: unknown tables {', '.join(sorted(unknown))}")
    return config


@lru_cache(maxsize=1)
def settings():
    return load_settings()


def save_conversation_settings(backend, model, *, url=None, path=None):
    """Update only provider settings, preserving other TOML and comments."""
    path = Path(path or SETTINGS_PATH)
    if backend not in ("gemini", "ollama", "pmm", "openai_compat"):
        raise ValueError("Choose a supported AI provider.")
    model = model.strip()
    if not model:
        raise ValueError("Enter a model name.")
    updates = {"conversation": {"backend": backend}, backend: {"model": model}}
    if backend == "openai_compat":
        if not valid(url, "url"):
            raise ValueError("Enter a valid HTTP or HTTPS service URL.")
        updates[backend]["url"] = url.strip()
    text = path.read_text(encoding="utf-8")
    for section, fields in updates.items():
        header = re.search(rf"(?m)^[ \t]*\[{re.escape(section)}\][ \t]*(?:#.*)?$", text)
        if header is None:
            raise ValueError(f"Missing [{section}] in settings.")
        next_header = re.search(r"(?m)^[ \t]*\[[^\]]+\]", text[header.end():])
        end = header.end() + next_header.start() if next_header else len(text)
        body = text[header.end():end]
        for key, value in fields.items():
            pattern = re.compile(rf"(?m)^([ \t]*{re.escape(key)}[ \t]*=[ \t]*)(\"(?:\\.|[^\"\\])*\"|'[^']*')([ \t]*(?:#.*)?)$")
            replacement = lambda match: match.group(1) + json.dumps(value, ensure_ascii=False) + match.group(3)
            if pattern.search(body):
                body = pattern.sub(replacement, body, count=1)
            else:
                body = "\n" + key + " = " + json.dumps(value, ensure_ascii=False) + body
        text = text[:header.end()] + body + text[end:]
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".settings-", delete=False) as temp:
            temp_name = temp.name
            temp.write(text)
        os.chmod(temp_name, path.stat().st_mode & 0o777)
        load_settings(Path(temp_name))
        os.replace(temp_name, path)
        temp_name = None
        settings.cache_clear()
    finally:
        if temp_name is not None:
            os.unlink(temp_name)
