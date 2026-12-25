"""Lock-free double-buffered shared-memory RGB24 frame ring for 60 fps webcam PiP.

Zero third-party dependencies beyond NumPy so both the Python 3.12 Google GNM sidecar
and the Python 3.10 Qt desktop app share live mirrored preview frames in RAM (/dev/shm)
with zero disk I/O and zero JPEG encode/decode overhead.
"""
from __future__ import annotations

import mmap
import os
from pathlib import Path
import struct
import time

import numpy as np

_MAGIC = b"KATEPIP1"
_HEADER_FMT = "<8sQIIQ"
_HEADER_SIZE = 64


class PreviewFrameWriter:
    """Single-producer writer for a 2-slot RGB24 shared-memory preview buffer."""

    def __init__(self, path: str | Path, width: int = 320, height: int = 240) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3
        self.total_bytes = _HEADER_SIZE + 2 * self.frame_bytes
        self._seq = 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(self._fd, self.total_bytes)
        self._mm = mmap.mmap(self._fd, self.total_bytes, access=mmap.ACCESS_WRITE)
        struct.pack_into(_HEADER_FMT, self._mm, 0, _MAGIC, 0, self.width, self.height, 0)

    def write_rgb(self, rgb: np.ndarray) -> int:
        if self._mm is None:
            return self._seq
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.shape != (self.height, self.width, 3):
            raise ValueError(f"Expected {(self.height, self.width, 3)}, got {arr.shape}")
        next_seq = self._seq + 1
        slot = next_seq & 1
        offset = _HEADER_SIZE + slot * self.frame_bytes
        self._mm[offset : offset + self.frame_bytes] = memoryview(arr).cast("B")
        struct.pack_into(_HEADER_FMT, self._mm, 0, _MAGIC, next_seq, self.width, self.height, time.time_ns())
        self._seq = next_seq
        return next_seq

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None


class PreviewFrameReader:
    """Single-consumer zero-lock reader for the 2-slot RGB24 shared-memory buffer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._size: int = 0

    def _ensure_open(self) -> bool:
        if self._mm is not None:
            return True
        if not self.path.is_file():
            return False
        try:
            st = self.path.stat()
            if st.st_size < _HEADER_SIZE:
                return False
            self._fd = os.open(str(self.path), os.O_RDONLY)
            self._mm = mmap.mmap(self._fd, st.st_size, access=mmap.ACCESS_READ)
            self._size = st.st_size
            return True
        except OSError:
            self.close()
            return False

    def read_latest(self, *, last_seq: int = 0, max_age_s: float = 3.0) -> tuple[int, np.ndarray | None]:
        """Return (seq, rgb_copy) if a newer fresh frame exists, else (last_seq, None)."""
        if not self._ensure_open() or self._mm is None:
            return (last_seq, None)
        now_ns = time.time_ns()
        max_age_ns = int(max_age_s * 1e9)
        for _ in range(2):
            magic, seq1, width, height, ts_ns = struct.unpack_from(_HEADER_FMT, self._mm, 0)
            if magic != _MAGIC or seq1 == 0 or width == 0 or height == 0:
                return (last_seq, None)
            if (now_ns - ts_ns) > max_age_ns:
                return (last_seq, None)
            if seq1 == last_seq:
                return (last_seq, None)
            frame_bytes = width * height * 3
            slot = seq1 & 1
            offset = _HEADER_SIZE + slot * frame_bytes
            if offset + frame_bytes > self._size:
                return (last_seq, None)
            raw = self._mm[offset : offset + frame_bytes]
            _, seq2, _, _, _ = struct.unpack_from(_HEADER_FMT, self._mm, 0)
            if seq2 == seq1 or (seq2 - seq1) == 1:
                # Double-buffer guarantees slot (seq1 & 1) was untouched while seq2 <= seq1 + 1.
                arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(height, width, 3)
                return (seq1, arr)
        return (last_seq, None)

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        self._size = 0
