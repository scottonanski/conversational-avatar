"""Resident audio.cpp Kokoro, on a private Unix socket."""
import http.client
import json
import socket
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config import settings


class _Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Kokoro:
    def __init__(self, root, model):
        self.directory = TemporaryDirectory(prefix="avatar-tts-")
        self.socket = str(Path(self.directory.name) / "tts.sock")
        self.process = None
        try:
            with open(self.directory.name + "/server.log", "w") as log:
                self.process = subprocess.Popen([
                    str(root / "audiocpp_server"), "--host", "unix:" + self.socket,
                    "--backend", "cpu", "--threads", str(settings()["voice"]["cpu_threads"]), "--model", str(model),
                    "--family", "kokoro_tts", "--model-id", "kokoro", "--task", "tts",
                    "--mode", "offline", "--no-ui",
                ], stdout=log, stderr=log)
            deadline = time.monotonic() + 8
            while not Path(self.socket).exists():
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    error = Path(self.directory.name, "server.log").read_text()[-800:]
                    raise RuntimeError(f"Kokoro server startup failed. {error}")
                time.sleep(.025)
        except BaseException:
            self.close()
            raise

    def speak(self, text, path, voice, language):
        client = _Connection(self.socket, timeout=15)
        try:
            client.request("POST", "/v1/audio/speech", json.dumps({
                "model": "kokoro", "input": text, "voice": voice, "language": language,
            }), {"Content-Type": "application/json"})
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Kokoro HTTP {response.status}. {response.read(600).decode(errors='replace')}")
            path.write_bytes(response.read())
        finally:
            client.close()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.directory.cleanup()
