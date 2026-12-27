"""Non-blocking client for the Google GNM v4.0 CPU webcam perception worker.

Spawns `app/vision/gnm_worker.py` under the configured Python 3.12+ GNM venv
so K.A.T.E.'s Python 3.10 runtime gains real-time 729-landmark face tracking
and 3D head pose with zero GPU VRAM overhead and zero dependency conflicts.
"""
from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from app.config import ROOT, settings

LOG = logging.getLogger("her")
WORKER_SCRIPT = ROOT / "app/vision/gnm_worker.py"
PREFIX = "GNM_JSON:"


class GNMWatcher:
    """Lifecycle and latest-snapshot holder for the Google GNM webcam sidecar."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = settings().get("vision", {}) if config is None else config
        self.enabled = bool(cfg.get("enabled", False))
        self.send_image = bool(cfg.get("send_image", True))
        self.show_preview = bool(cfg.get("show_preview", True))
        self.preview_fps = int(cfg.get("preview_fps", 60))
        self.camera_index = int(cfg.get("camera_index", 0))
        self.fps = int(cfg.get("fps", 6))
        raw_python = (os.environ.get("KATE_GNM_PYTHON") or cfg.get("gnm_python") or "").strip()
        if raw_python:
            candidate = Path(raw_python).expanduser()
            self.gnm_python = candidate if candidate.is_absolute() else (ROOT / candidate)
        else:
            self.gnm_python = None

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._tmpdir: TemporaryDirectory | None = None
        self._snapshot_path: Path | None = None
        self._preview_shm_path: Path | None = None
        self._latest: dict | None = None
        self._latest_ts: float = 0.0
        self._state = "off"

    def start(self) -> bool:
        if not self.enabled:
            self._state = "off"
            return False
        if self.gnm_python is None or not self.gnm_python.is_file():
            self._state = "no-venv"
            LOG.info("GNM vision skipped: gnm_python not found at %s", self.gnm_python)
            return False
        if not WORKER_SCRIPT.is_file():
            self._state = "missing"
            return False
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            self._stop.clear()
            self._state = "starting"
            if self._tmpdir is None:
                shm_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
                self._tmpdir = TemporaryDirectory(prefix="kate_gnm_", dir=shm_root)
            self._snapshot_path = Path(self._tmpdir.name) / "webcam_latest.jpg"
            self._preview_shm_path = Path(self._tmpdir.name) / "webcam_preview.shm"
            cmd = [
                str(self.gnm_python),
                str(WORKER_SCRIPT),
                "--camera",
                str(self.camera_index),
                "--fps",
                str(self.fps),
            ]
            if self.send_image:
                cmd.extend(["--snapshot-path", str(self._snapshot_path), "--snapshot-interval", "0.45"])
            if self.show_preview:
                cmd.extend(["--preview-shm", str(self._preview_shm_path), "--preview-fps", str(self.preview_fps)])
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self._state = "error"
                LOG.warning("GNM vision failed to start: %s", exc)
                return False
            self._thread = threading.Thread(target=self._reader, name="avatar-gnm-vision", daemon=True)
            self._thread.start()
            return True

    def _handle_message(self, data: dict) -> None:
        status = data.get("status")
        with self._lock:
            if status == "ready":
                self._state = "ready"
                LOG.info("Google GNM vision ready: %s", data)
            elif status == "unavailable":
                self._state = "no-cam"
                self._latest = None
                self._latest_ts = 0.0
                LOG.info("Google GNM vision unavailable: %s", data.get("error"))
            elif status == "stale":
                self._state = "stalled"
                self._latest = None
                self._latest_ts = 0.0
                LOG.warning("Google GNM vision stalled (no fresh frames for %ss)", data.get("stale_s"))
            elif status == "error":
                self._state = "error"
                self._latest = None
                self._latest_ts = 0.0
                LOG.warning("Google GNM vision error: %s", data.get("error"))
            elif status == "ok":
                self._state = "live"
                self._latest = data
                self._latest_ts = time.monotonic()

    def _reader(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                if self._stop.is_set():
                    break
                line = raw.strip()
                if not line.startswith(PREFIX):
                    continue
                try:
                    data = json.loads(line[len(PREFIX):])
                except ValueError:
                    continue
                self._handle_message(data)
        except Exception as exc:
            LOG.warning("GNM vision reader stopped: %s", exc)
        finally:
            with self._lock:
                if self._state in ("starting", "ready", "live") and not self._stop.is_set():
                    self._state = "stopped"

    def snapshot(self, max_age_s: float = 3.0) -> dict | None:
        with self._lock:
            if self._latest is None:
                return None
            if (time.monotonic() - self._latest_ts) > max_age_s:
                return None
            return dict(self._latest)

    def cue(self) -> str | None:
        # Live facial feedback should never react to a stale webcam frame.
        snap = self.snapshot(max_age_s=.5)
        if not snap or not snap.get("present"):
            return None
        return snap.get("cue")

    def _fresh_snapshot_path(self, max_age_s: float) -> Path | None:
        with self._lock:
            if self._state in ("stalled", "no-cam", "error"):
                return None
            path = self._snapshot_path
        if path is None or not path.is_file():
            return None
        try:
            st = path.stat()
            if (time.time() - st.st_mtime) > max_age_s or st.st_size == 0:
                return None
            return path
        except OSError:
            return None

    def preview_shm_path(self) -> Path | None:
        """Return the active 60 fps shared-memory preview buffer path if ready."""
        with self._lock:
            path = self._preview_shm_path
        if path is None or not path.is_file():
            return None
        return path

    def preview_image_path(self, max_age_s: float = 3.0) -> Path | None:
        """Return the latest webcam JPEG path for local UI self-view, independent of send_image."""
        return self._fresh_snapshot_path(max_age_s=max_age_s)

    def latest_image_path(self, max_age_s: float = 5.0) -> Path | None:
        """Return the latest webcam JPEG path for LLM turns if send_image is enabled."""
        if not self.send_image:
            return None
        return self._fresh_snapshot_path(max_age_s=max_age_s)

    def latest_image_b64(self, max_age_s: float = 5.0) -> str | None:
        """Return the latest webcam frame as base64 JPEG if freshly captured."""
        path = self.latest_image_path(max_age_s=max_age_s)
        if path is None:
            return None
        try:
            return base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            return None

    def status_text(self) -> str:
        with self._lock:
            state = self._state
            latest = self._latest
            fresh = latest is not None and (time.monotonic() - self._latest_ts) <= 3.0
        if state == "live" and fresh and latest is not None:
            cam_tag = "+cam" if latest.get("has_image") else ""
            if latest.get("present"):
                cue = latest.get("cue", "attentive")
                yaw = latest.get("yaw", 0.0)
                return f"{cue}{cam_tag} (yaw {yaw:+.0f}°)"
            return "cam live (no face)" if latest.get("has_image") else "away"
        return state

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        with self._lock:
            proc = self._proc
            thread = self._thread
            tmpdir = self._tmpdir
            self._proc = None
            self._thread = None
            self._tmpdir = None
            self._snapshot_path = None
            self._preview_shm_path = None
            self._state = "off"
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
            except OSError:
                pass
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        if tmpdir is not None:
            try:
                tmpdir.cleanup()
            except OSError:
                pass
