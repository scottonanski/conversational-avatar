"""Call PMM's existing one-shot CLI from the avatar's turn worker."""
import fcntl
import json
import logging
import os
import subprocess
from pathlib import Path


def ollama_target():
    model = os.getenv("PMM_MODEL")
    if model:
        # Mirror the one-shot CLI's provider prefixes. Other colons belong to model tags.
        prefix, separator, name = model.partition(":")
        if separator and prefix.lower() in ("openai", "opencode-go", "dummy"):
            return None
        if separator and prefix.lower() == "ollama":
            model = name
    elif (os.getenv("PMM_PROVIDER") or "ollama").lower() != "ollama":
        return None
    return (os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model or os.getenv("PMM_OLLAMA_MODEL", "llama3"))


def managed_reply(text):
    sibling_checkout = Path(__file__).resolve().parents[3] / "persistent-mind-model-v1.0"
    root = Path(os.getenv("PMM_ROOT") or sibling_checkout).expanduser().resolve()
    python = Path(os.getenv("PMM_PYTHON") or root / ".venv/bin/python").expanduser()
    if not (root / "pmm/runtime/oneshot_cli.py").is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(
            f"PMM checkout or Python environment unavailable at {root}. "
            "Set up the standalone PMM checkout before starting Kate."
        )

    state = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state")
    ledger = Path(os.getenv("PMM_DB") or state / "kate-pmm/experiment.db").expanduser().resolve()
    ledger.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    command = [str(python.absolute()), "-m", "pmm.runtime.oneshot_cli", "--db", str(ledger)]
    model = os.getenv("PMM_MODEL")
    if model:
        command.extend(("--model", model))
    target = ollama_target()
    if target and target[1].partition(":")[0] == "granite4.2":
        command.append("--spoken")

    lock_path = ledger.with_name(ledger.name + ".kate.lock")
    try:
        with lock_path.open("a") as lock:
            # Leave the lock held by the CLI if this avatar process exits first.
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = subprocess.run(
                command, cwd=root, input=text, capture_output=True, encoding="utf-8",
                pass_fds=(lock.fileno(),), timeout=210,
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
