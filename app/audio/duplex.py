"""Session-owned PipeWire WebRTC echo cancellation for the avatar's streams."""
import json
import logging
import os
import subprocess
import time
from app.config import settings


def _pulse(*args):
    return subprocess.check_output(["pactl", *args], text=True, timeout=4).strip()


class EchoRoute:
    def __init__(self):
        self.module = None
        self.source = f"avatar_mic_{os.getpid()}"
        self.sink = f"avatar_speaker_{os.getpid()}"

    def open(self):
        config = settings()["audio"]
        source = config.get("microphone_source") or next(
            (row["name"] for row in json.loads(_pulse("-f", "json", "list", "sources"))
             if "USB_Condenser_Microphone" in row["name"]), None)
        source = source or _pulse("get-default-source")
        sink = config.get("speaker_sink") or _pulse("get-default-sink")
        self.module = _pulse(
            "load-module", "module-echo-cancel", f"source_master={source}",
            f"sink_master={sink}", f"source_name={self.source}", f"sink_name={self.sink}",
            "aec_method=webrtc", "use_master_format=1",
            "aec_args=analog_gain_control=0 digital_gain_control=0")
        import sounddevice as sd

        for _ in range(30):
            devices = {(item["name"], item["hostapi"]): i
                       for i, item in enumerate(sd.query_devices())}
            pulse_api = next(i for i, api in enumerate(sd.query_hostapis())
                             if api["name"] == "PulseAudio")
            if (self.source, pulse_api) in devices and (self.sink, pulse_api) in devices:
                return devices[self.source, pulse_api], devices[self.sink, pulse_api]
            time.sleep(.05)
        raise RuntimeError("PortAudio could not see the echo-cancelled devices")

    def close(self):
        if self.module is not None:
            try:
                _pulse("unload-module", self.module)
            except (OSError, subprocess.SubprocessError):
                logging.getLogger(__name__).warning("Could not unload echo cancellation route %s",
                                                   self.module)
            finally:
                self.module = None
