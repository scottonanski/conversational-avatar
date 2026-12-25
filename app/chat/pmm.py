"""Run one turn of Kate's own PMM (pmm) from the avatar's turn worker.

Kate's PMM is an independent copy of the PMM source inside K.A.T.E. (see pmm/PROVENANCE.md).
It runs in the avatar's own Python environment and never imports the standalone PMM checkout.
"""
import fcntl
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from app.config import ROOT, settings


def ollama_target():
    model = os.getenv("PMM_MODEL", settings()["pmm"]["model"])
    if model:
        # Mirror the one-shot CLI's provider prefixes. Other colons belong to model tags.
        prefix, separator, name = model.partition(":")
        if separator and prefix.lower() in ("openai", "opencode-go", "dummy"):
            return None
        if separator and prefix.lower() == "ollama":
            model = name
    elif (os.getenv("PMM_PROVIDER") or "ollama").lower() != "ollama":
        return None
    return (os.getenv("OLLAMA_BASE_URL", settings()["pmm"]["ollama_url"]),
            model or os.getenv("PMM_OLLAMA_MODEL", "llama3"))


def managed_reply(text, *, image_path=None, visual_cue=None):
    root = ROOT
    if not (root / "pmm/runtime/oneshot_cli.py").is_file():
        raise RuntimeError(f"Kate's PMM is missing at {root}.")
    python = Path(sys.executable)

    state = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state")
    ledger = Path(os.getenv("PMM_DB") or state / "kate-pmm/experiment.db").expanduser().resolve()
    ledger.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    command = [str(python.absolute()), "-m", "pmm.runtime.oneshot_cli", "--db", str(ledger)]
    model = os.getenv("PMM_MODEL", settings()["pmm"]["model"])
    if model:
        command.extend(("--model", model))
    command.append("--spoken")
    if image_path is not None and Path(image_path).is_file():
        command.extend(("--image-path", str(image_path)))
    if visual_cue:
        command.extend(("--visual-cue", str(visual_cue)))

    lock_path = ledger.with_name(ledger.name + ".kate.lock")
    try:
        with lock_path.open("a") as lock:
            # Leave the lock held by the CLI if this avatar process exits first.
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = subprocess.run(
                command, cwd=root, input=text, capture_output=True, encoding="utf-8",
                pass_fds=(lock.fileno(),), timeout=210,
                env={**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                     "OLLAMA_BASE_URL": os.getenv("OLLAMA_BASE_URL", settings()["pmm"]["ollama_url"])},
            )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("PMM turn timed out. Check the ledger before retrying.") from exc
    except OSError as exc:
        raise RuntimeError(f"PMM turn could not run ({exc.strerror}).") from exc

    try:
        result = json.loads(process.stdout)
    except ValueError as exc:
        raise RuntimeError(f"PMM returned invalid JSON (exit {process.returncode}).") from exc
    if not isinstance(result, dict):
        raise RuntimeError("PMM returned an invalid result.")
    if process.returncode or "error" in result:
        raise RuntimeError(f"PMM CLI failed (exit {process.returncode}): {result.get('error', 'no detail')}")
    status = result.get("generation_status", "missing status")
    if status != "complete":
        failure = result.get("generation_failure") or {}
        detail = (failure.get("meta") or {}).get("error_category")
        raise RuntimeError(f"PMM generation failed: {status}" + (f" ({detail})" if detail else ""))
    reply = result.get("assistant")
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("PMM completed the turn without a visible reply.")
    logging.getLogger("her").info("PMM recorded events %s", result.get("event_range"))
    return reply
