#!/usr/bin/env python3
"""K.A.T.E. desktop application.

Chat (local Ollama or diagnostic backends) + Visual (resident FLOAT Fast, persistent motion
state across speaking/listening/thinking) + Audio (mic, Cactus Whistle,
Kokoro bf_lily, clocked A/V playback). One continuous visual timeline.

Usage:
  ./launch-avatar.sh --selftest            # no models, exit 0/1
  ./launch-avatar.sh --check-mic           # devices + capture level
  ./launch-avatar.sh --scripted-turn "..." # headless E2E -> review mp4
  ./launch-avatar.sh                       # full window
"""
import re
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from uuid import uuid4

import logging
import os
os.environ.setdefault("FLOAT_LOG_LEVEL", "WARNING")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
warnings.filterwarnings("ignore")

LOG = logging.getLogger("her")
if not LOG.handlers:
    _fh = logging.FileHandler("/tmp/her.log")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    LOG.addHandler(_fh)
    LOG.setLevel(logging.INFO)
LOG.info("=== app start ===")

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[0]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "third_party/fast-float"))

from app.animation.emotion import EmotionController, build_turn_visual_context  # noqa: E402
from app.animation.idle_bank import IdleClip, IdleMotionBank  # noqa: E402
from app.chat import ChatSession  # noqa: E402
from app.config import save_conversation_settings, settings


def _read_proc_stat():
    with open("/proc/stat") as stat:
        v = list(map(int, stat.readline().split()[1:]))
    return v[3] + v[4], sum(v)


def cpu_pct():
    try:
        i0, t0 = _read_proc_stat()
        time.sleep(0.2)
        i1, t1 = _read_proc_stat()
        return round(100 * (1 - (i1 - i0) / max(1, t1 - t0)), 1)
    except Exception:
        return -1.0


class _CpuSampler:
    """Non-blocking /proc/stat CPU sampler computing delta between periodic polls."""

    def __init__(self):
        self._prev = None

    def sample(self):
        try:
            cur = _read_proc_stat()
            prev = self._prev
            self._prev = cur
            if prev is None:
                return 0.0
            di = cur[0] - prev[0]
            dt = max(1, cur[1] - prev[1])
            return round(100.0 * (1.0 - di / dt), 1)
        except Exception:
            return -1.0


def rss_mb():
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS"):
                    return round(float(line.split()[1]) / 1024)
    except Exception:
        pass
    return -1


def vram_mb():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free_b, total_b = torch.cuda.mem_get_info()
            return int((total_b - free_b) // (1024 * 1024))
    except Exception:
        pass
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=5).stdout.strip()
        return int(o.split()[0])
    except Exception:
        return -1


def speech_segments(reply, limit):
    """Keep sentences intact when possible and bound each Kokoro input."""
    for sentence in re.split(r"(?<=[.!?])\s+", reply):
        remaining = sentence.strip()
        while len(remaining) > limit:
            boundary = max((i for i, char in enumerate(remaining[:limit + 1])
                            if char.isspace()), default=0)
            boundary = boundary or limit
            yield remaining[:boundary]
            remaining = remaining[boundary:].lstrip()
        if remaining:
            yield remaining


@dataclass
class Turn:
    files: TemporaryDirectory
    start: float = field(default_factory=time.perf_counter)
    id: str = field(default_factory=lambda: uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)
    text: str = ""
    reply: str = ""
    wav: Path | None = None
    frames: list = field(default_factory=list)
    player: object = None
    presented: bool = False
    motion_track: object = None
    idle_bridge_frame: object = None
    parts: list = field(default_factory=list)
    finished: bool = True
    idle_prefetched: bool = False
    queued_parts: int = 0
    pmm_recorded: bool = False
    playback_partial: bool = False
    handoff_slot: int | None = None
    handoff_candidate: tuple | None = None
    handoff_carry: dict | None = None
    handoff_clip: str | None = None
    seed_carry: dict | None = None
    reconcile_mono: float | None = None
    post_speech_intent: str = "neutral"
    pause_clip: IdleClip | None = None
    in_pause: bool = False
    resume_frame: int = 0
    last_consumed: int = 0
    last_progress: float = 0.


class Coordinator:
    def __init__(self, runs_dir=None, hands_free=None):
        from app.audio import audio as A
        self.A = A
        self.chat = ChatSession()
        self.vis = None
        self.vision = None
        self.audio = None
        self.audio_status = "closed"
        self.runs = Path(runs_dir or BASE / "runs_live")
        self.runs.mkdir(exist_ok=True)
        self.state = "boot"
        self.transcript = deque(maxlen=200)
        self.dropped = 0
        self.turn_latencies = deque(maxlen=200)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._idle_cancel = None
        self._wake_idle = threading.Event()
        self._response_started = False
        self._turn = None
        self._turn_worker = None
        self._engine_worker = None
        self._tele_worker = None
        self._voice_worker = None
        self.hands_free = settings()["audio"]["hands_free"] if hands_free is None else hands_free
        self.voice_provisional = False
        self._capture_resume = 0.0
        self._voice_interrupt = None
        self._voice_pending = None
        self._warm_worker = None
        self._sil_seq = []
        self._clock_start = time.monotonic()
        self._idle_slot = 0
        self._idle_track = None
        self._idle_next = None
        self._idle_cached = False
        self._idle_next_cached = False
        self._idle_bank = IdleMotionBank()
        self._recorded_motion = None
        self._listener = None
        self._init_recorded_motion()
        self.emotion = EmotionController()
        self._last_interaction_mono = time.monotonic()
        self.chat._mind_busy_cb = self._is_live_interaction_busy
        self._candidate = None
        self._painted = None
        self._interrupt_return_carry = None
        self._awaiting_interrupt_bridge = False
        self._interrupt_wait_since = 0.0
        self._lookaway_exit_requested = False
        self._decode_lead_frames = 3.0
        self._last_logged_idle_clip = None
        self._tele = {"cpu": -1.0, "ram": -1, "vram": -1}
        self._last_idx = -1
        self._wait_for_paint = False

    def _init_recorded_motion(self):
        """Load the installed KATE controller and register its gestures before playback."""
        anim_cfg = settings().get("animation", {})
        self._listener = None
        if not anim_cfg.get("recorded_motion", False):
            self._recorded_motion = None
            self._idle_bank.transition_cost = None
            self._idle_bank.set_recorded_specs([])
            return
        try:
            from app.animation.recorded_motion import load_performance
            lib = load_performance()
        except Exception as exc:
            LOG.warning("KATE motion unavailable (%s). Using plain FLOAT.", exc)
            lib = None
        self._recorded_motion = lib
        self._idle_bank.transition_cost = getattr(lib, "transition_cost", None)
        if lib is not None:
            from app.animation.listening import Listener
            self._listener = Listener()
            idle_specs = lib.idle_segment_specs()
            self._idle_bank.set_recorded_specs(idle_specs)
            LOG.info("KATE performance active with %d gestures from %s", len(idle_specs), lib.cache_path)
        else:
            self._idle_bank.set_recorded_specs([])

    def _speech_motion(self, count, text, cue, intent, first=True):
        cfg = settings()["animation"]
        lib = self._recorded_motion
        if not lib or not cfg.get("recorded_motion") or not cfg.get("recorded_motion_speech", True):
            return {}
        weight = float(cfg.get("recorded_motion_speech_weight", .45))
        if weight <= 0:
            return {}
        options = {"entry_mouth_projector": lib.mouth_subspace_factors()} if first else {}
        options["motion_refiner"] = lib.speech(text, intent, weight, count)
        return options

    def _is_live_interaction_busy(self):
        return (
            self.voice_provisional
            or self.state != "listening"
            or (time.monotonic() - self._last_interaction_mono) < 1.2
        )

    def ensure_audio(self, in_device=None, out_device=None):
        self.audio = self.A.get_shared()
        route_error = None
        if (settings()["audio"]["echo_cancellation"]
                and in_device is None and out_device is None and self.audio.echo_route is None):
            from app.audio.duplex import EchoRoute

            route = EchoRoute()
            try:
                source, sink = route.open()
                output_ok, output = self.audio.open_output(sink)
                input_ok, capture = self.audio.open_input(source)
                if not (output_ok and input_ok):
                    raise RuntimeError(f"{output}; {capture}")
                self.audio.echo_route = route
            except Exception as exc:
                self.audio.close()
                route.close()
                route_error = str(exc)
            else:
                self.audio_status = "USB/system mic with WebRTC echo cancellation"
                LOG.info("audio devices: %s (%s; %s)", self.audio_status, output, capture)
                return self.audio_status
        output_ok, output = self.audio.open_output(out_device)
        input_ok, capture = self.audio.open_input(in_device)
        self.audio_status = f"{output}; {capture}"
        if route_error:
            self.transcript.append(("sys", "Spoken interruption unavailable. " + route_error))
        LOG.log(logging.INFO if output_ok and input_ok else logging.WARNING,
                "audio devices: %s", self.audio_status)
        return self.audio_status

    def set_conversation(self, backend, model, url=""):
        with self._lock:
            if (self.state != "listening" or self._turn is not None or
                    (self._turn_worker is not None and self._turn_worker.is_alive()) or
                    (self._warm_worker is not None and self._warm_worker.is_alive())):
                raise RuntimeError("Please wait until K.A.T.E. has finished starting or speaking.")
            previous = self.chat
            save_conversation_settings(backend, model, url=url)
            if previous.backend == "pmm" and backend == "pmm" and previous._mind is not None:
                from pmm.mind.engine import resolve_mind_engine
                previous._mind.swap_engine(resolve_mind_engine(model.strip()))
                self.transcript.append(("sys", f"Mind engine swapped -> {model.strip()} (same Merkle-MemeGraph)"))
                return
            current = ChatSession(backend=backend)
            current._mind_busy_cb = self._is_live_interaction_busy
            # The settings dialog selects the configured local Ollama provider,
            # even if this process was originally launched in cloud mode.
            current._cloud_model = None
            if previous.backend != "pmm" and backend != "pmm":
                current.history = list(previous.history)
            self.chat = current
            if previous._mind is not None:
                previous.close()
            elif previous._ollama_target:
                if (backend == "ollama" and previous._ollama_target ==
                        (settings()["ollama"]["url"].rstrip("/"), model.strip())):
                    current._ollama_target = previous._ollama_target
                else:
                    previous.close()
            self.transcript.append(("sys", f"AI provider: {backend}; model: {model.strip()}"))

    def ensure_visual(self):
        if self.vis is None:
            from app.animation.visual import VisualEngine
            self.vis = VisualEngine()
            if self._recorded_motion is not None:
                self.vis.prepare_word_alignment()

    def start(self):
        # Budget for the initial decoded batch when the Qt presentation
        # clock is running. Later turns adapt this from observed readiness.
        self._decode_lead_frames = 6.

        def boot_and_listen():
            try:
                self.ensure_audio()
                if self._stop.is_set():
                    return
                if self.chat.streaming:
                    self._warm_worker = threading.Thread(target=self._warm_conversation,
                                                         name="avatar-warmup")
                    self._warm_worker.start()
                self.ensure_visual()
                with self._lock:
                    if self._stop.is_set():
                        return
                    self.state = "listening"
                LOG.info("boot complete: audio=%s", self.audio_status)
                self.listen_loop(self._stop)
            except Exception as exc:
                LOG.exception("avatar startup or listening failed")
                with self._lock:
                    if not self._stop.is_set():
                        self.state = "error"
                        self.transcript.append(("sys", str(exc)))

        def sample():
            cpu_sampler = _CpuSampler()
            while not self._stop.is_set():
                self._tele = {"cpu": cpu_sampler.sample(), "ram": rss_mb(),
                              "vram": (self.vis.vram_peak if self.vis else 0) or vram_mb()}
                self._stop.wait(1)

        self._engine_worker = threading.Thread(target=boot_and_listen, name="avatar-engine")
        self._tele_worker = threading.Thread(target=sample, name="avatar-telemetry")
        self._engine_worker.start()
        self._tele_worker.start()
        self._voice_worker = threading.Thread(target=self._listen_for_voice, name="avatar-voice")
        self._voice_worker.start()
        if settings().get("vision", {}).get("enabled", False):
            try:
                from app.vision.gnm_watcher import GNMWatcher
                self.vision = GNMWatcher()
                self.vision.start()
            except Exception as exc:
                LOG.warning("GNM vision initialization skipped: %s", exc)
                self.vision = None

    def _warm_conversation(self):
        try:
            self.chat.warmup()
        except (OSError, RuntimeError) as exc:
            LOG.warning("local LLM warm-up failed: %s", exc)
        if not self._stop.is_set():
            with TemporaryDirectory() as directory:
                _, detail = self.A.synthesize("Hello there.", Path(directory) / "warmup.wav")
                LOG.info("Kokoro warm-up: %s", detail)
        if not self._stop.is_set():
            try:
                self.A.load_transcriber()
            except Exception as exc:
                LOG.warning("Whistle warm-up failed: %s", exc)

    def service_voice(self):
        """Apply audio cancellation and turn admission on the GUI thread."""
        with self._lock:
            if self._voice_interrupt is not None:
                turn = self._voice_interrupt
                self._voice_interrupt = None
                if self._turn is turn and self.state == "speaking":
                    LOG.info("spoken interruption of turn %s", turn.id)
                    self.cancel_turn()
            if not self.hands_free:
                self._voice_pending = None
            if self._voice_pending is not None and self.submit_turn(capture=self._voice_pending):
                LOG.info("automatic microphone utterance: %d samples", len(self._voice_pending))
                self._voice_pending = None

    def _auto_capture_allowed(self):
        return (self.hands_free and self.state == "listening" and self.audio is not None
                and time.monotonic() >= self._capture_resume
                and not self.audio.output_blocks_capture(guard=0 if self.audio.echo_route else .3))

    def _listen_for_voice(self):
        from app.animation.listening import VoiceProsody
        from app.audio.voice import VoiceActivity

        prosody = VoiceProsody()
        detector = None
        cursor = 0
        blocked = True
        try:
            while not self._stop.wait(0.025):
                with self._lock:
                    audio = self.audio
                    speaking = self._turn if self.state == "speaking" else None
                    duplex = bool(self.hands_free and audio is not None and audio.echo_route
                                  and getattr(audio._in_stream, "active", False)
                                  and getattr(audio._out_stream, "active", False))
                    allowed = self._auto_capture_allowed() or (duplex and speaking is not None)
                    # Preserve the interrupting utterance through the output drain.
                    if duplex and detector is not None and detector.provisional:
                        allowed |= self.state == "listening"
                if audio is None:
                    continue
                if not allowed or blocked:
                    cursor = audio.frames_captured
                    if not blocked and detector is not None:
                        detector.reset()
                        prosody.reset()
                    self.voice_provisional = False
                    blocked = not allowed
                    continue
                if detector is None:
                    detector = VoiceActivity()
                    cursor = audio.frames_captured
                cursor, pcm, overrun = audio.capture_since(cursor)
                if overrun:
                    detector.reset()
                    prosody.reset()
                    self.voice_provisional = False
                    continue
                was_provisional = detector.provisional
                utterance = detector.feed(pcm) if len(pcm) else None
                self.voice_provisional = detector.provisional
                beat = prosody.feed(pcm, detector.provisional) if self._listener is not None else None
                with self._lock:
                    if self._listener and beat and self.state == "listening" and self.hands_free:
                        self._listener.voice(self._session_slot(), beat)
                    if (duplex and speaking is not None and not was_provisional
                            and (detector.provisional or utterance is not None)):
                        self._voice_interrupt = speaking
                    if utterance is not None:
                        if duplex and self.state in ("speaking", "listening"):
                            self._voice_pending = utterance
                        elif self._auto_capture_allowed() and self.submit_turn(capture=utterance):
                            LOG.info("automatic microphone utterance: %d samples", len(utterance))
        except Exception:
            LOG.exception("automatic microphone detection stopped")
            with self._lock:
                self.hands_free = False
                self.voice_provisional = False
                self.transcript.append(("sys", "Automatic speech detection failed."))

    def _session_slot(self):
        return int((time.monotonic() - self._clock_start) * 25)

    def _painted_carry(self):
        if self._painted is None:
            return None
        _, track, index = self._painted
        return track.at(index) if track is not None else None

    def mark_painted(self, candidate):
        with self._lock:
            if candidate is not None:
                self._painted = candidate
                if self._idle_bank.transition_cost:
                    carry = self._painted_carry()
                    self._idle_bank.painted_seam = carry["seam"] if carry else None

    def _reset_idle(self):
        if self._idle_cancel is not None:
            self._idle_cancel.set()
        self._sil_seq = []
        self._idle_track = None
        self._idle_next = None
        self._idle_cached = False
        self._idle_next_cached = False
        self._lookaway_exit_requested = False
        self._idle_bank.reset_playback()

    def _hold_painted(self):
        self._candidate = self._painted
        return self._painted[0] if self._painted is not None else None

    def _render_visual(self, wav, *, limit, cancel, emo, carry, track_motion=True,
                       seed=15, e_cfg_scale=None, prev_emo=None, loop_target_tail=None,
                       on_frames=None, on_track_ready=None,
                       recorded_motion_override=None,
                       reconcile_entry_carry=None, entry_mouth_projector=None, motion_refiner=None):
        """Invoke vis.render_frames while staying compatible with minimal test stubs."""
        kwargs = {"limit": limit, "cancel": cancel, "emo": emo, "carry": carry, "track_motion": track_motion}
        extra = {}
        if seed != 15:
            extra["seed"] = seed
        if e_cfg_scale is not None:
            extra["e_cfg_scale"] = e_cfg_scale
        if prev_emo is not None:
            extra["prev_emo"] = prev_emo
        if loop_target_tail is not None:
            extra["loop_target_tail"] = loop_target_tail
        if on_frames is not None:
            extra["on_frames"] = on_frames
        if on_track_ready is not None:
            extra["on_track_ready"] = on_track_ready
        if motion_refiner is not None:
            extra["motion_refiner"] = motion_refiner
        if recorded_motion_override is not None:
            extra["recorded_motion_override"] = recorded_motion_override
        if reconcile_entry_carry is not None:
            extra["reconcile_entry_carry"] = reconcile_entry_carry
        if entry_mouth_projector is not None:
            extra["entry_mouth_projector"] = entry_mouth_projector
        if extra:
            import inspect
            try:
                sig = inspect.signature(self.vis.render_frames)
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                for k, v in extra.items():
                    if has_var_kw or k in sig.parameters:
                        kwargs[k] = v
            except (TypeError, ValueError):
                pass
        return self.vis.render_frames(wav, **kwargs)

    def listen_loop(self, stop):
        import soundfile as sf
        import numpy as np
        import torch

        cached_mode = bool(settings()["animation"].get("cached_idle", True))
        with TemporaryDirectory() as directory:
            wav_cache: dict[int, Path] = {}

            def silence_wav(n_frames: int) -> Path:
                p = wav_cache.get(n_frames)
                if p is None:
                    p = Path(directory) / f"listening_{n_frames}.wav"
                    sf.write(p, np.zeros(n_frames * 640, np.float32), 16000)
                    wav_cache[n_frames] = p
                return p

            while not (stop.is_set() or self._stop.is_set()):
                job = None
                with self._lock:
                    turn = self._turn
                    has_turn_frames = bool(turn is not None and (turn.parts or turn.frames))
                    after_speech = (self.state == "speaking" and turn is not None and turn.finished and
                                    not turn.in_pause and
                                    has_turn_frames and not turn.idle_prefetched)
                    if cached_mode:
                        if self._interrupt_return_carry is not None and self.state == "listening":
                            cancel = self._idle_cancel = threading.Event()
                            carry = self._interrupt_return_carry
                            self._interrupt_return_carry = None
                            hub = self._idle_bank.hub_carry
                            job = ("interrupt_bridge", 18, 15, carry,
                                   hub["prev_x"] if hub is not None else None, None)
                        elif self._lookaway_exit_requested and self.state == "listening":
                            self._lookaway_exit_requested = False
                            window = self._idle_bank.plan_return(self._session_slot(), 12)
                            hub = self._idle_bank.hub_carry
                            if window is not None and hub is not None:
                                cancel = self._idle_cancel = threading.Event()
                                job = ("lookaway_exit", 12, 15, window.carry, hub["prev_x"], window)
                            else:
                                cancel = None
                        elif after_speech:
                            cancel = self._idle_cancel = threading.Event()
                            if turn.parts:
                                _, _, idle_frames, track = turn.parts[-1]
                            else:
                                idle_frames, track = turn.frames, turn.motion_track
                            carry = track.at(len(idle_frames) - 1) if track is not None else self._painted_carry()
                            turn.idle_prefetched = True
                            hub = self._idle_bank.hub_carry
                            post_intent = getattr(turn, "post_speech_intent", "neutral")
                            if self._recorded_motion is not None:
                                post_intent = self._recorded_motion.recovery_intent(post_intent, turn.reply)
                                n_br = self._recorded_motion.recovery_frames(post_intent)
                            elif post_intent in ("amused", "warm", "joyful"):
                                n_br = 30
                            else:
                                n_br = 25
                            job = ("bridge", n_br, 15, carry,
                                   hub["prev_x"] if hub is not None else None, (turn, post_intent))
                        elif self.state == "listening" and self._idle_bank.hub_carry is None:
                            # Fast 15-frame calm settle establishes the shared neutral hub anchor.
                            cancel = self._idle_cancel = threading.Event()
                            rec_lib = self._recorded_motion
                            hub_tgt = (
                                torch.from_numpy(np.repeat(rec_lib.portrait_r_s[None, :], 10, axis=0))
                                if rec_lib is not None else None
                            )
                            job = ("hub", 15, 15, self._painted_carry(), hub_tgt, None)
                        elif self.state == "listening":
                            rec_spec = self._idle_bank.next_missing_recorded_spec()
                            response = (self._idle_bank.response_window(self._session_slot(), self._listener)
                                        if self._listener is not None else None)
                            if response is not None:
                                cancel = self._idle_cancel = threading.Event()
                                carry = response.carry
                                job = ("response", response.event.length, 15, carry, None, response)
                            elif rec_spec is not None and self._recorded_motion is not None:
                                cancel = self._idle_cancel = threading.Event()
                                hub = self._idle_bank.hub_carry
                                job = ("rec_clip", rec_spec.n_frames25, 15, hub, hub["prev_x"], rec_spec)
                            else:
                                spec = self._idle_bank.next_missing_spec()
                                if spec is not None:
                                    cancel = self._idle_cancel = threading.Event()
                                    hub = self._idle_bank.hub_carry
                                    job = ("clip", spec[2], spec[3], hub, hub["prev_x"], spec)
                                else:
                                    cancel = None
                        else:
                            cancel = None
                    else:
                        if after_speech:
                            cancel = self._idle_cancel = threading.Event()
                            if turn.parts:
                                _, _, idle_frames, track = turn.parts[-1]
                            else:
                                idle_frames, track = turn.frames, turn.motion_track
                            carry = track.at(len(idle_frames) - 1) if track is not None else self._painted_carry()
                            turn.idle_prefetched = True
                            job = ("legacy", 25, 15, carry, None, None)
                        elif self.state in ("listening", "thinking") and self._idle_next is None:
                            cancel = self._idle_cancel = threading.Event()
                            carry = (self._idle_track.at(len(self._sil_seq) - 1)
                                     if self._idle_track is not None else self._painted_carry())
                            job = ("legacy", 25, 15, carry, None, None)
                        else:
                            cancel = None
                if cancel is None or job is None:
                    # A live interruption wakes the renderer immediately.
                    # Synchronous replay uses its own clock and wait hook.
                    if stop is self._stop and cached_mode:
                        self._wake_idle.wait(.05)
                        self._wake_idle.clear()
                    else:
                        stop.wait(.05 if cached_mode else .01)
                    continue
                kind, n_frames, seed, carry, target_tail, spec = job
                try:
                    rec_override = None
                    bridge_turn = None
                    bridge_intent = "neutral"
                    if kind == "response":
                        from app.animation.listening import response_path
                        emo_arg, e_cfg = "neutral", .90
                        rec_override = response_path(self._recorded_motion, spec.event,
                                                     spec.original(), carry)
                    elif kind == "rec_clip" and spec is not None and self._recorded_motion is not None:
                        emo_arg = "neutral"
                        e_cfg = 0.90
                        hub_anchor = (
                            carry["prev_x"][0, -1].detach().cpu().numpy()
                            if isinstance(carry, dict) and "prev_x" in carry else None
                        )
                        if self._idle_bank.transition_cost:
                            # Learned paths already return to the hub with zero
                            # velocity. A second loop closure flattens the tail.
                            target_tail = None
                        rec_override = self._recorded_motion.evaluate_idle_trajectory_512(
                            spec, hub_anchor_512=hub_anchor
                        )
                    elif (kind in ("bridge", "interrupt_bridge", "lookaway_exit")
                          and self._recorded_motion is not None
                          and carry is not None and target_tail is not None):
                        if kind == "bridge":
                            bridge_turn, bridge_intent = spec
                        emo_arg, e_cfg = "neutral", .90
                        rec_override = self._recorded_motion.recovery(
                            carry, target_tail.reshape(-1, 512)[-1].numpy(), n_frames,
                            intent=bridge_intent)
                    elif kind == "bridge" and isinstance(spec, tuple):
                        bridge_turn, bridge_intent = spec
                        emo_arg = "neutral"
                        e_cfg = 0.90
                        if bridge_intent in ("amused", "warm", "joyful"):
                            emo_arg = torch.tensor((0.0, 0.0, 0.0, 0.40, 0.60, 0.0, 0.0), dtype=torch.float32)
                            e_cfg = 1.00
                    elif spec is not None and kind == "clip":
                        emo_arg = torch.tensor(spec[4], dtype=torch.float32)
                        e_cfg = spec[5]
                    else:
                        emo_arg = "neutral"
                        e_cfg = 0.90

                    live_frames: list = []
                    live_track = None
                    int_queued = False

                    def _on_live_track(tr):
                        nonlocal live_track
                        live_track = tr

                    def _on_response_frames(idx, batch):
                        with self._lock:
                            if (cancel.is_set() or stop.is_set() or idx != len(live_frames)
                                    or (self.state != "listening" and spec.inserted is None)):
                                return
                            live_frames.extend(batch)
                            if self._idle_bank.accept_response(
                                    spec, live_frames, live_track, self._session_slot(), streaming=True):
                                self._response_started = True

                    def _on_int_frames(_idx, batch):
                        nonlocal int_queued
                        with self._lock:
                            if cancel.is_set() or stop.is_set() or self.state != "listening":
                                return
                            live_frames.extend(batch)
                            if not int_queued and len(live_frames) >= 2:
                                int_queued = True
                                self._idle_bank.queue_bridge(
                                    IdleClip("interrupt_return", "bridge", live_frames, live_track),
                                    immediate=True,
                                )
                                self._awaiting_interrupt_bridge = False

                    frames, _, _, track = self._render_visual(
                        silence_wav(n_frames),
                        limit=n_frames,
                        cancel=cancel,
                        emo=emo_arg,
                        seed=seed,
                        e_cfg_scale=e_cfg,
                        carry=carry,
                        track_motion=True,
                        loop_target_tail=target_tail,
                        on_frames={"interrupt_bridge": _on_int_frames, "response": _on_response_frames}.get(kind),
                        on_track_ready=_on_live_track if kind in ("interrupt_bridge", "response") else None,
                        recorded_motion_override=rec_override,
                    )
                    if len(frames) != n_frames:
                        raise RuntimeError("listening render returned %d frames" % len(frames))
                    with self._lock:
                        if not cancel.is_set() and not stop.is_set():
                            if kind == "hub":
                                if track is not None:
                                    self._idle_bank.set_hub_carry(track.at(n_frames - 1))
                                self._idle_bank.queue_bridge(IdleClip("hub_settle", "bridge", frames, track))
                            elif kind == "interrupt_bridge":
                                if int_queued:
                                    already = len(live_frames)
                                    if already < len(frames):
                                        live_frames.extend(frames[already:])
                                    if self._idle_bank._active is not None and self._idle_bank._active.name == "interrupt_return":
                                        self._idle_bank._active.track = track
                                elif self.state == "listening":
                                    self._idle_bank.queue_bridge(
                                        IdleClip("interrupt_return", "bridge", frames, track),
                                        immediate=True,
                                    )
                                self._awaiting_interrupt_bridge = False
                            elif kind == "lookaway_exit":
                                if self.state == "listening" and self._lookaway_exit_requested:
                                    self._idle_bank.accept_return(spec, frames, track, self._session_slot())
                                self._lookaway_exit_requested = False
                            elif kind == "bridge":
                                # Discard stale end-of-reply bridge if the turn was cancelled mid-speech.
                                if bridge_turn is None or not bridge_turn.cancel.is_set():
                                    if self._idle_bank.hub_carry is None and track is not None:
                                        self._idle_bank.set_hub_carry(track.at(n_frames - 1))
                                    self._idle_bank.queue_bridge(
                                        IdleClip(
                                            "speech_return", "bridge", frames, track,
                                            expression_tag=bridge_intent,
                                            turn_id=bridge_turn.id if bridge_turn is not None else None,
                                        ),
                                        immediate=False,
                                    )
                            elif kind == "response":
                                accepted = ((self.state == "listening" or spec.inserted is not None)
                                            and self._idle_bank.accept_response(
                                                spec, frames, track, self._session_slot()))
                                LOG.info("listener %s from %s slot=%d accepted=%s", spec.event.kind,
                                         spec.event.source, spec.slot, accepted)
                            elif kind == "rec_clip" and spec is not None:
                                self._idle_bank.add_clip(IdleClip(
                                    name=spec.name,
                                    mood=spec.mood,
                                    frames=frames,
                                    track=track,
                                    clip_id=spec.clip_id,
                                    expression_tag=spec.expression_tag,
                                ))
                            elif kind == "clip" and spec is not None:
                                self._idle_bank.add_clip(IdleClip(spec[0], spec[1], frames, track))
                            else:
                                self._idle_next = (frames, track)
                                self._idle_next_cached = False
                except CancelledError:
                    if kind == "interrupt_bridge":
                        with self._lock:
                            self._awaiting_interrupt_bridge = False
                except Exception:
                    if kind == "interrupt_bridge":
                        with self._lock:
                            self._awaiting_interrupt_bridge = False
                    LOG.exception("listening render failed")
                    stop.wait(0.25)
                finally:
                    with self._lock:
                        self._idle_cancel = None
                        self._response_started = False

    def _begin_turn(self):
        if (self._stop.is_set() or self.state != "listening" or self._turn is not None
                or (self._turn_worker is not None and self._turn_worker.is_alive())):
            return None
        self._last_interaction_mono = time.monotonic()
        self._turn = Turn(TemporaryDirectory(prefix="turn_", dir=self.runs))
        if self._listener is not None:
            self._listener.pending = None
        self.state = "thinking"
        return self._turn

    def submit_turn(self, text=None, *, capture=None):
        with self._lock:
            turn = self._begin_turn()
            if turn is None:
                return False
            self._turn_worker = threading.Thread(target=self._prepare_turn, args=(turn, text, capture),
                                                 kwargs={"incremental": True},
                                                 name="avatar-turn")
            self._turn_worker.start()
            return True

    def turn_text(self, text):
        """Synchronous preparation for the scripted diagnostic."""
        with self._lock:
            turn = self._begin_turn()
            if turn is None:
                return {"error": "avatar is busy"}
            self._turn_worker = threading.current_thread()
        try:
            return self._prepare_turn(turn, text)
        finally:
            with self._lock:
                if self._turn_worker is threading.current_thread():
                    self._turn_worker = None

    def _require_active(self, turn):
        if self._turn is not turn or turn.cancel.is_set() or self._stop.is_set():
            raise CancelledError()

    def _prepare_turn(self, turn, text, capture=None, *, incremental=False):
        metrics = {"turn_id": turn.id}
        try:
            if text is None:
                with TemporaryDirectory() as directory:
                    mic = Path(directory) / "mic.wav"
                    if capture is None:
                        self.A.record_seconds(mic, 4.0)
                    else:
                        import soundfile as sf
                        sf.write(mic, capture, self.audio.in_sr)
                    with self._lock:
                        self._require_active(turn)
                    started = time.perf_counter()
                    text, via = self.A.transcribe(mic)
                    if not text:
                        raise RuntimeError("microphone: %s" % via)
                    LOG.info("turn %s transcribed in %.3fs (%s)", turn.id,
                             time.perf_counter() - started, via)
            with self._lock:
                self._require_active(turn)
                turn.text = text
                self.transcript.append(("you", text))
            want_image = self.vision is not None and settings().get("vision", {}).get("send_image", True)
            vctx = build_turn_visual_context(self.vision, send_image=want_image)
            user_cue = vctx["user_cue"]
            self.chat.visual_cue = vctx["visual_cue"]
            self.chat.visual_image_path = vctx["visual_image_path"]
            self.chat.visual_image_b64 = vctx["visual_image_b64"]
            self.chat.visual_status = vctx["visual_status"]
            self.chat.visual_perception = vctx["visual_perception"]
            if self.chat.streaming and incremental:
                self._stream_reply(turn, user_cue=user_cue)
                return metrics
            started = time.perf_counter()
            reply = self.chat.generate(text)
            metrics["llm_s"] = round(time.perf_counter() - started, 3)
            is_pmm = self.chat.backend == "pmm"
            with self._lock:
                if is_pmm:
                    turn.pmm_recorded = True
                    LOG.info("turn %s PMM reply recorded in %.3fs", turn.id, metrics["llm_s"])
                    self.transcript.append(("PMM recorded", reply))
                    if turn.cancel.is_set() or self._stop.is_set():
                        self.transcript.append(("sys", "PMM playback cancelled before it started."))
                self._require_active(turn)
                if not is_pmm and not incremental:
                    turn.reply = reply
            if is_pmm:
                self._stream_reply(turn, speech_segments(reply, min(260, self.A.MAX_TTS_CHARACTERS)), user_cue=user_cue)
                return metrics
            if incremental:
                # A provider returning all the text at once can still stream
                # its decoded frames. Waiting for the full sentence here
                # leaves the reserved outgoing pose far behind the display.
                self._stream_reply(turn, (reply,), user_cue=user_cue)
                return metrics
            started = time.perf_counter()
            wav, via = self.A.synthesize(reply, Path(turn.files.name) / "speech.wav")
            metrics.update(tts_s=round(time.perf_counter() - started, 3), tts_via=via)
            if wav is None:
                raise RuntimeError(via)
            import soundfile as sf
            info = sf.info(wav)
            if info.frames > self.A.MAX_SPEECH_SECONDS * info.samplerate:
                raise RuntimeError("speech exceeds the %d-second playback limit" %
                                   self.A.MAX_SPEECH_SECONDS)
            expected = self.A.expected_video_frames(wav)
            carry = self._start_speech_render(turn)
            emo_mode = settings()["animation"].get("emotion_mode", "tone_gnm")
            base_e_cfg = float(settings()["animation"].get("e_cfg_scale", 1.2))
            plan = self.emotion.plan_speech(
                reply, user_text=turn.text, user_cue=user_cue, mode=emo_mode, base_e_cfg=base_e_cfg
            )
            turn.post_speech_intent = plan.post_speech_intent
            metrics["emotion"] = plan.label
            metrics["intent"] = plan.intent
            frames, first, wall, track = self._render_visual(
                wav, limit=expected, cancel=turn.cancel, emo=plan.as_float_input(),
                prev_emo=plan.prev_as_tensor(), e_cfg_scale=plan.e_cfg_scale,
                carry=carry, track_motion=True,
                reconcile_entry_carry=self._make_entry_reconciler(turn, user_cue),
                **self._speech_motion(expected, reply, user_cue, plan.intent),
            )
            if not frames or len(frames) != expected:
                raise RuntimeError("rendered %d frames, expected %d" % (len(frames), expected))
            with self._lock:
                self._require_active(turn)
                turn.wav, turn.frames, turn.motion_track = wav, frames, track
                self.state = "ready"
            metrics.update(render_ttff_s=round(first, 3), render_wall_s=round(wall, 3),
                           frames=len(frames), turn_s=round(time.perf_counter() - turn.start, 3))
        except CancelledError:
            metrics["error"] = "turn cancelled"
        except Exception as exc:
            metrics["error"] = str(exc)
            with self._lock:
                if self._turn is turn:
                    self._turn = None
                    turn.files.cleanup()
                    self.state = "listening"
                    self.transcript.append(("sys", "turn failed: %s" % exc))
                    LOG.exception("turn %s failed", turn.id)
                elif self.chat.backend == "pmm":
                    self.transcript.append(("sys", "cancelled PMM turn failed: %s" % exc))
                    LOG.exception("cancelled PMM turn %s failed", turn.id)
        finally:
            self.chat.visual_cue = None
            self.chat.visual_image_path = None
            self.chat.visual_image_b64 = None
            self.chat.visual_status = None
            self.chat.visual_perception = None
            with self._lock:
                if self._turn is not turn:
                    turn.files.cleanup()
        return metrics

    def _make_entry_reconciler(self, turn, user_cue=None):
        """Return a pre-decode callback that reserves the exact upcoming idle handoff frame and
        provides its latent carry right after chunk 0 ODE completes (before StyleGAN2 decode).
        """
        def _reconcile():
            with self._lock:
                if self._turn is not turn or turn.cancel.is_set() or self._stop.is_set():
                    return None
                if not self._idle_bank.has_any:
                    return None
                lead = int(round(max(2.0, min(9.0, self._decode_lead_frames))))
                slot_now = self._session_slot()
                res = self._idle_bank.reserve_handoff(
                    slot_now,
                    lead,
                    state=self.state,
                    user_cue=user_cue,
                    hearing_user=self.voice_provisional,
                )
                if res is None:
                    return self._painted_carry()
                turn.idle_bridge_frame = res["frame"]
                turn.handoff_candidate = (res["frame"], res["track"], res["local_idx"])
                turn.handoff_slot = res["handoff_slot"]
                turn.handoff_carry = res["carry"]
                turn.handoff_clip = res["clip_name"]
                turn.reconcile_mono = time.monotonic()
                LOG.info(
                    "turn %s entry handoff reserved: slot=%d->%d (lead=%d) clip=%s[%d] t=%.3fs",
                    turn.id, slot_now, res["handoff_slot"], lead, res["clip_name"],
                    res["local_idx"], turn.reconcile_mono - self._clock_start,
                )
                return res["carry"]
        return _reconcile

    def _start_speech_render(self, turn, speech_frames=None):
        with self._lock:
            self._require_active(turn)
            # An already visible reaction must finish delivering its return
            # frames. The entry reconciler will pick the exact painted pose.
            if self._idle_cancel is not None and not self._response_started:
                self._idle_cancel.set()
            self._awaiting_interrupt_bridge = False
            self._interrupt_return_carry = None
            self.state = "rendering"
            if self._idle_cached or self._idle_bank.has_any:
                # Cached forward-only idle bank: seed ODE from current/upcoming idle pose while
                # letting idle keep animating smoothly; exact pre-decode handoff reconciliation
                # aligns frame 0 to the actual outgoing idle frame right before StyleGAN2 decode.
                self._idle_next = None
                self._idle_next_cached = False
                turn.idle_bridge_frame = None
                carry = self._painted_carry()
                turn.seed_carry = carry
                return carry
            if self._idle_track is not None:
                if speech_frames is not None:
                    # Reserve enough already-rendered motion to cover this FLOAT
                    # request. Continue at the exact slot used as its motion carry.
                    desired = max(1, int(25 * (.20 + speech_frames / 90)))
                    remaining = max(0, self._idle_slot + len(self._sil_seq) - self._session_slot())
                    if self._idle_next is not None and desired > remaining:
                        frames, track = self._idle_next
                        frames = frames[:desired - remaining]
                        self._idle_next = (frames, track)
                        turn.idle_bridge_frame = frames[-1]
                        return track.at(len(frames) - 1)
                    end = len(self._sil_seq) - max(0, remaining - desired)
                    self._sil_seq = self._sil_seq[:end]
                self._idle_next = None
                turn.idle_bridge_frame = self._sil_seq[-1]
                return self._idle_track.at(len(self._sil_seq) - 1)
            self._idle_next = None
            return self._painted_carry()

    def _prepare_phrase_pause(self, turn):
        """Prepare a return from the last syllable while waiting for more text or audio.

        Only the turn worker calls this, between complete renders. It never
        adds PCM to the speech clock. A timely next sentence discards the
        unused return without changing either sentence.
        """
        import numpy as np
        import soundfile as sf

        with self._lock:
            self._require_active(turn)
            hub = self._idle_bank.hub_carry
            if (self.state != "speaking" or self._recorded_motion is None or hub is None
                    or turn.in_pause or turn.pause_clip is not None or not turn.parts
                    or turn.queued_parts != len(turn.parts)):
                return
            request = turn.player.request
            if request.total - request.consumed > .48 * self.audio.out_sr:
                return
            _, _, frames, track = turn.parts[-1]
            if track is None or not frames:
                return
            carry = track.at(len(frames) - 1)
        n = 18
        wav = Path(turn.files.name) / "phrase-pause.wav"
        sf.write(wav, np.zeros(n * 640, np.float32), 16000)
        target = hub["prev_x"]
        codes = self._recorded_motion.recovery(carry, target[0, -1].numpy(), n)
        frames, _, _, track = self._render_visual(
            wav, limit=n, cancel=turn.cancel, emo="neutral", e_cfg_scale=.90, carry=carry,
            loop_target_tail=target, recorded_motion_override=codes)
        with self._lock:
            self._require_active(turn)
            if len(frames) == n and track is not None:
                turn.pause_clip = IdleClip("phrase_pause", "bridge", frames, track, turn_id=turn.id)

    def _stream_reply(self, turn, segments=None, *, user_cue=None):
        import numpy as np
        import soundfile as sf

        prepared = Queue()
        started = time.perf_counter()
        stop_producing = threading.Event()

        def synthesize_sentences():
            try:
                sentences = self.chat.sentences(turn.text, stop_producing) if segments is None else segments
                for index, sentence in enumerate(sentences):
                    if turn.cancel.is_set() or stop_producing.is_set():
                        break
                    if not index:
                        LOG.info("turn %s first sentence %.3fs after submitted text", turn.id,
                                 time.perf_counter() - started)
                    wav, detail = self.A.synthesize(sentence, Path(turn.files.name) / f"speech{index}.wav")
                    if wav is None:
                        raise RuntimeError(detail)
                    LOG.info("turn %s sentence %d synthesized: %s", turn.id, index + 1, detail)
                    prepared.put((sentence, wav))
            except Exception as exc:
                prepared.put(exc)
            finally:
                prepared.put(None)

        out_sr = self.audio.out_sr if self.audio is not None else self.A.TTS_SR
        with self._lock:
            self._require_active(turn)
            turn.finished = False
        producer = threading.Thread(target=synthesize_sentences, name="avatar-synthesis")
        producer.start()
        try:
            carry = None
            total_samples = 0
            while not turn.cancel.is_set():
                try:
                    part = prepared.get(timeout=.05)
                except Empty:
                    self._prepare_phrase_pause(turn)
                    continue
                if part is None:
                    if not turn.parts:
                        raise RuntimeError("local language model returned no spoken response")
                    break
                if isinstance(part, Exception):
                    raise part
                sentence, wav = part
                pcm, sr = sf.read(wav, dtype="float32")
                if sr != out_sr or pcm.ndim != 1:
                    raise RuntimeError("Kokoro produced unexpected PCM format")
                # Each sentence starts on a 25 Hz slot of the shared audio clock.
                pcm = np.pad(pcm, (0, -len(pcm) % (sr // 25)))
                total_samples += len(pcm)
                bounded_samples = len(pcm) if turn.pmm_recorded else total_samples
                if bounded_samples > self.A.MAX_SPEECH_SECONDS * sr:
                    raise RuntimeError("response exceeds the playback limit")
                sf.write(wav, pcm, sr)
                count = len(pcm) // (sr // 25)
                part_index = len(turn.parts)
                with self._lock:
                    self._require_active(turn)
                    turn.pause_clip = None
                    resuming = turn.in_pause
                    if resuming:
                        carry = self._painted_carry()
                new_entry = part_index == 0 or resuming
                if part_index == 0:
                    carry = self._start_speech_render(turn, speech_frames=count)
                anim_cfg = settings()["animation"]
                emo_mode = anim_cfg.get("emotion_mode", "tone_gnm")
                base_e_cfg = float(anim_cfg.get("e_cfg_scale", 1.2))
                live_cue = (self.vision.cue() if self.vision is not None else None) or user_cue
                plan = self.emotion.plan_speech(
                    sentence, user_text=turn.text, user_cue=live_cue, mode=emo_mode, base_e_cfg=base_e_cfg
                )
                if plan.post_speech_intent == "empathetic":
                    turn.post_speech_intent = "empathetic"
                elif plan.post_speech_intent in ("amused", "warm", "joyful") and turn.post_speech_intent != "empathetic":
                    turn.post_speech_intent = plan.post_speech_intent

                # The same prebuffer works for subsequent clauses. Slow synthesis
                # must not also cost the entire next sentence's decode time.
                prebuffer = min(count, 8)
                live_frames: list = []
                live_track_ref: list = [None]
                stream_started = False

                def _on_track_ready(live_track):
                    live_track_ref[0] = live_track

                def _on_part_frames(_idx, batch):
                    nonlocal stream_started
                    with self._lock:
                        if self._turn is not turn or turn.cancel.is_set() or self._stop.is_set():
                            return
                        live_frames.extend(batch)
                        if stream_started and turn.queued_parts > part_index:
                            turn.frames.extend(batch)
                        elif not stream_started and len(live_frames) >= prebuffer:
                            stream_started = True
                            if new_entry and turn.reconcile_mono is not None:
                                dec_frames = (time.monotonic() - turn.reconcile_mono) * 25.0 + 1.0
                                self._decode_lead_frames = .7*self._decode_lead_frames + .3*max(2., min(9., dec_frames))
                            turn.parts.append((sentence, pcm, live_frames, live_track_ref[0]))
                            if part_index == 0:
                                turn.wav = wav
                                self.state = "ready"

                frames, ttff, wall, track = self._render_visual(
                    wav,
                    limit=count,
                    cancel=turn.cancel,
                    emo=plan.as_float_input(),
                    prev_emo=plan.prev_as_tensor(),
                    e_cfg_scale=plan.e_cfg_scale,
                    carry=carry,
                    track_motion=True,
                    on_frames=_on_part_frames,
                    on_track_ready=_on_track_ready,
                    reconcile_entry_carry=self._make_entry_reconciler(turn, live_cue) if new_entry else None,
                    **self._speech_motion(count, sentence, live_cue, plan.intent, first=new_entry),
                )
                if len(frames) != count:
                    raise RuntimeError(f"rendered {len(frames)} frames, expected {count}")
                carry = track.at(count - 1) if track is not None else None
                with self._lock:
                    self._require_active(turn)
                    if stream_started:
                        # Sync any remaining frames (if callback didn't push tail) and attach final track.
                        already = len(live_frames)
                        if already < len(frames):
                            tail = frames[already:]
                            live_frames.extend(tail)
                            if turn.queued_parts > part_index:
                                turn.frames.extend(tail)
                        turn.parts[part_index] = (sentence, pcm, live_frames, track)
                    else:
                        turn.parts.append((sentence, pcm, frames, track))
                        if len(turn.parts) == 1:
                            turn.wav = wav
                            self.state = "ready"
                LOG.info("turn %s sentence %d ready: %d frames, emo=%s, ttff=%.3fs, FLOAT %.3fs, turn %.3fs",
                         turn.id, len(turn.parts), count, plan.label, ttff, wall, time.perf_counter() - turn.start)
        except CancelledError:
            raise
        except Exception as exc:
            if not turn.parts:
                raise
            with self._lock:
                self._require_active(turn)
                turn.playback_partial = True
                self.transcript.append(("sys", "Reply ended early. " + str(exc)))
        finally:
            stop_producing.set()
            producer.join()
            with self._lock:
                turn.finished = True

    def _queue_speech_parts(self, turn):
        while turn.queued_parts < len(turn.parts):
            if turn.in_pause and self._awaiting_handoff(turn):
                return
            sentence, pcm, frames, _ = turn.parts[turn.queued_parts]
            if turn.queued_parts:
                if turn.pmm_recorded:
                    queued = self.audio.extend_output(turn.player.request, pcm, bound_pending=True)
                else:
                    queued = self.audio.extend_output(turn.player.request, pcm)
                if not queued:
                    return
                if turn.in_pause:
                    # Until the next DAC segment actually starts, keep the
                    # displayed join instead of replaying the last syllable.
                    turn.resume_frame = len(turn.frames)
                    turn.in_pause = False
                    self._idle_bank.reset_playback()
            turn.frames.extend(frames)
            turn.queued_parts += 1
            turn.reply = f"{turn.reply} {sentence}".strip()
            if turn.pmm_recorded:
                continue
            if turn.queued_parts == 1:
                self.transcript.append(("her", turn.reply))
            elif self.transcript and self.transcript[-1][0] == "her":
                self.transcript[-1] = ("her", turn.reply)
            else:
                self.transcript.append(("her", sentence))

    def cancel_turn(self):
        with self._lock:
            turn = self._turn
            if turn is None:
                return
            was_speaking = self.state == "speaking"
            interrupted_carry = self._painted_carry() if was_speaking else None
            turn.cancel.set()
            if turn.player is not None:
                if self.audio.echo_route is None:
                    self._capture_resume = time.monotonic() + 0.3
                turn.player.stop()
            # Always discard any stale return bridge built for the unplayed end of this turn.
            self._idle_bank.invalidate_bridge()
            if self.state in ("speaking", "rendering", "ready"):
                self._reset_idle()
            if was_speaking and interrupted_carry is not None and self._idle_bank.has_any:
                # Recover smoothly from the last DISPLAYED speech frame rather than jumping in
                # one frame to a neutral hub clip from the cached idle bank.
                self._interrupt_return_carry = interrupted_carry
                self._awaiting_interrupt_bridge = True
                self._interrupt_wait_since = time.monotonic()
                self._wake_idle.set()
                LOG.info("turn %s interrupted mid-speech: queued recovery bridge from displayed frame", turn.id)
            else:
                self._interrupt_return_carry = None
                self._awaiting_interrupt_bridge = False
            if turn.player is not None:
                self.chat.complete(turn.text, turn.reply, interrupted=True)
            if turn.pmm_recorded:
                message = ("PMM playback interrupted." if was_speaking
                           else "PMM playback cancelled before it started.")
                self.transcript.append(("sys", message))
            self._turn = None
            if turn.wav is not None and not (self._turn_worker and self._turn_worker.is_alive()):
                turn.files.cleanup()
            self._last_idx = -1
            self._last_interaction_mono = time.monotonic()
            self.state = "listening"

    def shutdown(self, timeout=30.0):
        with self._lock:
            self._stop.set()
            self._wake_idle.set()
            self.cancel_turn()
            if self._idle_cancel is not None:
                self._idle_cancel.set()
            self.state = "closing"
        deadline = time.monotonic() + timeout
        workers = (self._turn_worker, self._engine_worker, self._tele_worker,
                   self._voice_worker, self._warm_worker)
        for worker in workers:
            if worker is not None and worker is not threading.current_thread():
                worker.join(max(0, deadline - time.monotonic()))
        if any(w is not None and w is not threading.current_thread() and w.is_alive()
               for w in workers):
            return False
        if self.vision is not None:
            self.vision.stop()
            self.vision = None
        if self.audio is not None:
            self.audio.close()
            self.audio.close_synthesis()
        if self.vis is not None and hasattr(self.vis, "close"):
            self.vis.close()
        self.vis = None
        self.chat.close()
        return True

    def _awaiting_handoff(self, turn):
        return (self._wait_for_paint and turn.handoff_candidate is not None
                and (self._painted is None or self._painted[0] is not turn.idle_bridge_frame))

    def start_playback(self, *, wait_for_paint=False):
        with self._lock:
            self._wait_for_paint = wait_for_paint
            if self.state != "ready" or self._turn is None:
                return
            turn = self._turn
            slot_now = self._session_slot()
            if self._awaiting_handoff(turn):
                return
            # Log actual painted pose immediately before audio starts vs pose used to seed rendering.
            actual_carry = self._painted_carry()
            seeded_carry = turn.handoff_carry or turn.seed_carry
            pose_diff = -1.0
            if (isinstance(actual_carry, dict) and isinstance(seeded_carry, dict)
                    and "seam" in actual_carry and "seam" in seeded_carry):
                try:
                    pose_diff = float((actual_carry["seam"][:, -1] - seeded_carry["seam"][:, -1]).norm().item())
                except Exception:
                    pose_diff = -1.0
            LOG.info(
                "turn %s playback handoff: slot=%d target_slot=%s clip=%s pose_l2=%.4f t=%.3fs",
                turn.id, slot_now, turn.handoff_slot, turn.handoff_clip,
                pose_diff, time.monotonic() - self._clock_start,
            )
            if turn.post_speech_intent in ("amused", "warm", "joyful"):
                self._idle_bank.set_preferred_expression("warm")
            self._reset_idle()
            try:
                if self.audio is None:
                    raise RuntimeError("audio output unavailable")
                turn.player = self.A.Player(turn.wav, system=self.audio)
                turn.player.start()
                turn.last_progress = time.perf_counter()
            except Exception as exc:
                self.cancel_turn()
                self.transcript.append(("sys", "playback refused: %s" % exc))
                LOG.exception("turn %s playback failed", turn.id)
                return
            if turn.parts:
                self._queue_speech_parts(turn)
            elif self.chat.backend != "pmm":
                self.transcript.append(("her", turn.reply))
            self._last_idx = -1
            self.state = "speaking"

    def mark_presented(self):
        with self._lock:
            turn = self._turn
            if self.state == "speaking" and turn is not None and not turn.presented:
                turn.presented = True
                elapsed = round(time.perf_counter() - turn.start, 3)
                self.turn_latencies.append(elapsed)
                LOG.info("turn %s first speaking pixmap submitted after %.3fs", turn.id, elapsed)
                anchor = turn.player.dac_start_monotonic
                if anchor is not None:
                    LOG.info("turn %s first DAC sample at session %.6fs, clock read ±%.3fms",
                             turn.id, anchor - self._clock_start,
                             turn.player.clock_read_uncertainty * 1000)

    def _phrase_pause_frame(self, turn):
        if not turn.in_pause:
            self._idle_bank.queue_bridge(turn.pause_clip)
            turn.pause_clip = None
            turn.in_pause = True
            turn.handoff_slot = turn.handoff_candidate = turn.idle_bridge_frame = None
            turn.handoff_carry = turn.reconcile_mono = None
        slot = self._session_slot()
        if turn.handoff_candidate is not None and slot >= turn.handoff_slot:
            self._candidate = turn.handoff_candidate
        else:
            self._candidate = self._idle_bank.frame_at(slot, state="listening")
        return self._candidate[0], "phrase pause", 0.

    def current_frame(self):
        with self._lock:
            turn = self._turn
            if self.state == "speaking" and turn is not None:
                if turn.parts:
                    self._queue_speech_parts(turn)
                stream = self.audio._out_stream
                request = turn.player.request
                now = time.perf_counter()
                # A callback can have submitted everything while the device
                # clock is still stuck. Exempt gaps only after audible playback.
                active = stream is not None and stream.active
                played = active and turn.player.completed()
                if request.consumed != turn.last_consumed or played:
                    turn.last_progress, turn.last_consumed = now, request.consumed
                if not active:
                    self.cancel_turn()
                    self.transcript.append(("sys", "audio output stopped during playback"))
                elif now - turn.last_progress > 5:
                    self.cancel_turn()
                    self.transcript.append(("sys", "audio output stalled during playback"))
                elif turn.finished and turn.queued_parts == len(turn.parts) and played:
                    self.chat.complete(turn.text, turn.reply)
                    if turn.pmm_recorded and not turn.playback_partial:
                        self.transcript.append(("sys", "PMM playback completed."))
                    self.dropped += len(turn.frames) - 1 - self._last_idx
                    self._turn = None
                    turn.files.cleanup()
                    if self.audio.echo_route is None:
                        self._capture_resume = time.monotonic() + 0.3
                    self._last_interaction_mono = time.monotonic()
                    self.state = "listening"
                    self._last_idx = -1
                    return self._hold_painted(), "speaking-tail", 0.0
                elif turn.in_pause or (turn.pause_clip is not None and played):
                    return self._phrase_pause_frame(turn)
                else:
                    position = turn.player.pos()
                    if position is None:
                        return self._hold_painted(), "starting speech", 0.0
                    i = min(int(position * 25), len(turn.frames) - 1)
                    if i < turn.resume_frame:
                        return self._hold_painted(), "resuming speech", position
                    if i > self._last_idx + 1:
                        self.dropped += i - self._last_idx - 1
                    self._last_idx = i
                    frame = turn.frames[i]
                    track, local = turn.motion_track, i
                    for _, _, frames, part_track in turn.parts:
                        if local < len(frames):
                            track = part_track
                            break
                        local -= len(frames)
                    self._candidate = (frame, track, local)
                    return frame, "speaking", position
            if self.state in ("listening", "thinking", "rendering", "ready"):
                slot = self._session_slot()
                if (turn is not None and turn.handoff_candidate is not None
                        and slot >= turn.handoff_slot):
                    # Pin the outgoing pose if decoding ran late. Never play
                    # beyond the seam and then jump backwards as audio starts.
                    self._candidate = turn.handoff_candidate
                    return self._candidate[0], self.state, 0.0
                boundary = self._idle_slot + len(self._sil_seq)
                if self._idle_next is not None and (not self._sil_seq or slot >= boundary):
                    starting = not self._sil_seq
                    self._sil_seq, self._idle_track = self._idle_next
                    self._idle_next = None
                    self._idle_cached = self._idle_next_cached
                    self._idle_next_cached = False
                    # Keep contiguous batches on their existing slot grid. After a
                    # genuine gap, start from the next available presentation slot.
                    self._idle_slot = slot if starting or slot > boundary else boundary
                if self._sil_seq:
                    if self._idle_cached and len(self._sil_seq) > 1:
                        n = len(self._sil_seq)
                        span = 2 * (n - 1)
                        pos = max(0, slot - self._idle_slot) % span
                        i = pos if pos < n else span - pos
                    else:
                        i = min(slot - self._idle_slot, len(self._sil_seq) - 1)
                    frame = self._sil_seq[i]
                    self._candidate = (frame, self._idle_track, i)
                    return frame, self.state, 0.0
                if self._idle_bank.has_any:
                    if self.state == "listening" and self._awaiting_interrupt_bridge:
                        if self._idle_bank.has_bridge:
                            self._awaiting_interrupt_bridge = False
                        elif self.vis is not None and (time.monotonic() - self._interrupt_wait_since) < 0.75:
                            return self._hold_painted(), self.state, 0.0
                        else:
                            self._awaiting_interrupt_bridge = False
                    live_cue = self.vision.cue() if self.vision is not None else None
                    idle_state = self.state
                    was_thinking = self._idle_bank.active_is_thinking()
                    if self._listener is not None:
                        self._listener.observe(slot, live_cue, self.voice_provisional,
                                               self.chat.mind_activity(), self.state == "listening")
                        if self.state == "listening" and self._listener.glance(
                                slot, self._idle_bank.thinking_continues(slot)):
                            idle_state = "thinking"
                    picked = self._idle_bank.frame_at(
                        slot,
                        state=idle_state,
                        user_cue=live_cue,
                        hearing_user=self.voice_provisional,
                    )
                    self._lookaway_exit_requested = (
                        self.state == "listening" and self._idle_bank.active_is_thinking()
                        and (self.voice_provisional or idle_state == "listening"))
                    if (idle_state == "thinking" and self.state == "listening" and not was_thinking
                            and self._idle_bank.active_is_thinking()):
                        self._listener.glanced(slot)
                    if picked is not None:
                        frame, track, local = picked
                        dec = self._idle_bank.last_decision
                        if isinstance(dec, dict):
                            cur_key = (dec.get("clip_name"), dec.get("reason"), self._idle_bank._active_slot)
                            if cur_key != self._last_logged_idle_clip:
                                self._last_logged_idle_clip = cur_key
                                LOG.info(
                                    "idle clip: name=%s mood=%s id=%s tag=%s reason=%s slot=%d state=%s hearing=%s",
                                    dec.get("clip_name"), dec.get("mood"), dec.get("clip_id"),
                                    dec.get("expression_tag"),
                                    dec.get("reason"), slot, self.state, self.voice_provisional,
                                )
                        self._candidate = (frame, track, local)
                        return frame, self.state, 0.0
            return self._hold_painted(), self.state, 0.0


def selftest():
    ok = True

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail) if detail else ""))
        return bool(cond)
    c = ChatSession(backend="echo")
    ok &= check("chat-reply", "hello" in c.respond("hello"), c.history[-1]["content"][:60])
    ok &= check("chat-history", len(c.history) == 3, len(c.history))
    ok &= check("cpu-probe", cpu_pct() >= 0, cpu_pct())
    ok &= check("rss-probe", rss_mb() > 0, rss_mb())
    print("SELFTEST " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


def check_mic():
    import sounddevice as sd
    from app.audio import audio as A
    print("devices:")
    print(sd.query_devices())
    print("mic mean level (1 s):", round(A.mic_level(1.0), 5))
    return 0


def scripted_turn(text):
    import cv2
    import numpy as np
    co = Coordinator()
    co.ensure_visual()
    co.state = "listening"
    try:
        metrics = co.turn_text(text)
        print(__import__("json").dumps(metrics, indent=2))
        if "error" in metrics:
            return 1
        turn = co._turn
        frames = turn.frames
        with TemporaryDirectory() as directory:
            audio = turn.wav
            if turn.parts:
                import soundfile as sf

                frames = [frame for _, _, part_frames, _ in turn.parts for frame in part_frames]
                audio = Path(directory) / "speech.wav"
                sf.write(audio, np.concatenate([pcm for _, pcm, _, _ in turn.parts]), co.A.TTS_SR)
            video = str(Path(directory) / "video.mp4")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"),
                                     25, (frames[0].shape[1], frames[0].shape[0]))
            try:
                if not writer.isOpened():
                    raise RuntimeError("could not create scripted video")
                for frame in frames:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video,
                            "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", str(co.runs / "scripted_turn.mp4")],
                           check=True)
        strip = np.hstack([cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (200, 200))
                          for frame in frames[::max(1, len(frames) // 6)][:6]])
        cv2.imwrite(str(co.runs / "scripted_strip.png"), strip)
        print("review:", co.runs / "scripted_turn.mp4")
        return 0
    finally:
        co.shutdown()


def main_ui():
    from PySide6.QtCore import QRect, Qt, QTimer
    from PySide6.QtGui import QImage, QPainter, QPixmap
    from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QLineEdit,
                                   QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget)
    from app.ui.presentation import Profile
    from app.ui.theme import (ToggleSwitch, apply_studio_theme, format_transcript_html,
                              state_badge_spec)
    from app.ui.webcam_overlay import (PreviewFrameReader, paint_webcam_pip, pip_rect,
                                       prepare_webcam_pixmap, preview_pixmap_from_rgb)
    app = QApplication(sys.argv)
    apply_studio_theme(app)
    co = Coordinator()
    refs = {}
    co.presentation_profile = profile = Profile()

    class FaceLabel(QLabel):
        candidate = None
        _webcam_pixmap = None
        _last_pip_rect = None

        def set_webcam_pixmap(self, pixmap):
            if pixmap is None and self._webcam_pixmap is None:
                return
            self._webcam_pixmap = pixmap
            rect = pip_rect(self.width(), self.height()) if pixmap is not None else None
            if rect is not None and rect == self._last_pip_rect and rect[2] > 0:
                x, y, w, h = rect
                # Partial dirty-rect repaint keeps 60 fps PiP cheap without repainting Kate's portrait.
                self.update(QRect(max(0, x - 3), max(0, y - 3), w + 6, h + 6))
            else:
                self._last_pip_rect = rect
                self.update()

        def paintEvent(self, event):
            start = profile.now()
            super().paintEvent(event)
            if self._webcam_pixmap is not None:
                painter = QPainter(self)
                try:
                    paint_webcam_pip(painter, self.width(), self.height(), self._webcam_pixmap)
                finally:
                    painter.end()
            co.mark_painted(self.candidate)
            if co.state == "speaking" and self.candidate is not None:
                profile.record("widget_paint", start)
                turn = co._turn
                if profile.enabled and (self.candidate[1] is turn.motion_track or
                                        any(self.candidate[1] is part[3] for part in turn.parts)):
                    profile.paint(co._last_idx, turn.player.pos())

    class MainWin(QMainWindow):
        def closeEvent(self, e):
            if not co.shutdown(timeout=0.05):
                e.ignore()
                QTimer.singleShot(150, self.close)
                return
            refs["timer"].stop()
            LOG.info("window closed by user")
            e.accept()

        def keyPressEvent(self, e):
            k = refs.get("keys")
            if k is not None:
                k(e)
            else:
                super().keyPressEvent(e)

    win = MainWin()
    win.setWindowTitle("K.A.T.E. — Merkle-PMM" if co.chat.backend == "pmm" else "K.A.T.E.")
    img = FaceLabel("Warming up model…", alignment=Qt.AlignmentFlag.AlignCenter)
    img.setObjectName("avatar-face")
    img.setMinimumSize(480, 480)

    def _divider():
        line = QFrame()
        line.setObjectName("rail-divider")
        line.setFrameShape(QFrame.Shape.HLine)
        return line

    side = QVBoxLayout()
    side.setContentsMargins(16, 14, 16, 14)
    side.setSpacing(10)
    sidew = QFrame()
    sidew.setObjectName("studio-rail")
    sidew.setFrameShape(QFrame.Shape.NoFrame)
    sidew.setLayout(side)
    sidew.setMinimumWidth(340)
    sidew.setMaximumWidth(390)

    # Compact header bar: identity + active backend badge + quiet Mind/Settings triggers
    header = QHBoxLayout()
    header.setSpacing(8)
    brand = QLabel("K.A.T.E.")
    brand.setObjectName("brand-title")
    backend_badge = QLabel(co.chat.backend.upper())
    backend_badge.setObjectName("backend-badge")
    mind_button = QPushButton("Mind")
    mind_button.setObjectName("ghost-button")
    mind_button.setCursor(Qt.CursorShape.PointingHandCursor)
    settings_button = QPushButton("Settings")
    settings_button.setObjectName("ghost-button")
    settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
    header.addWidget(brand)
    header.addWidget(backend_badge)
    header.addStretch(1)
    header.addWidget(mind_button)
    header.addWidget(settings_button)
    side.addLayout(header)
    side.addWidget(_divider())

    # Live state strip: semantic colored dot + state label + subtle fullscreen shortcut hint
    status_row = QHBoxLayout()
    status_row.setSpacing(7)
    state_dot = QLabel()
    state_dot.setFixedSize(8, 8)
    state_dot.setStyleSheet("background:#94A3B8; border-radius:4px;")
    state = QLabel("Starting…")
    state.setObjectName("state-label")
    shortcut_hint = QLabel("P fullscreen · ESC cancel")
    shortcut_hint.setObjectName("shortcut-hint")
    status_row.addWidget(state_dot)
    status_row.addWidget(state)
    status_row.addStretch(1)
    status_row.addWidget(shortcut_hint)
    side.addLayout(status_row)

    # Conversation transcript
    hist = QTextEdit(readOnly=True)
    hist.setObjectName("transcript")
    hist.setFrameShape(QFrame.Shape.NoFrame)
    hist.setHtml(format_transcript_html(()))
    side.addWidget(hist, stretch=1)

    # Message composer
    row = QHBoxLayout()
    row.setSpacing(8)
    entry = QLineEdit()
    entry.setObjectName("chat-input")
    entry.setPlaceholderText("Message K.A.T.E.…")
    send = QPushButton("Send")
    send.setObjectName("primary-button")
    send.setCursor(Qt.CursorShape.PointingHandCursor)
    row.addWidget(entry, stretch=1)
    row.addWidget(send)
    side.addLayout(row)

    # Tactile switches + subtle audio diagnostic links
    side.addWidget(_divider())
    toggles_row = QHBoxLayout()
    toggles_row.setSpacing(14)
    hands_free = ToggleSwitch("Hands-free mic")
    hands_free.setChecked(co.hands_free)
    hands_free.toggled.connect(lambda enabled: setattr(co, "hands_free", enabled))
    show_webcam_preview = ToggleSwitch("Webcam PiP")
    show_webcam_preview.setChecked(bool(settings().get("vision", {}).get("show_preview", True)))
    toggles_row.addWidget(hands_free)
    toggles_row.addWidget(show_webcam_preview)
    toggles_row.addStretch(1)
    side.addLayout(toggles_row)

    testrow = QHBoxLayout()
    testrow.setSpacing(8)
    testmic = QPushButton("Test mic")
    testmic.setObjectName("ghost-button")
    testmic.setCursor(Qt.CursorShape.PointingHandCursor)
    testspk = QPushButton("Test speaker")
    testspk.setObjectName("ghost-button")
    testspk.setCursor(Qt.CursorShape.PointingHandCursor)
    testrow.addWidget(testmic)
    testrow.addWidget(testspk)
    testrow.addStretch(1)
    side.addLayout(testrow)

    audio_route = QLabel()
    audio_route.setObjectName("muted-meta")
    audio_route.setWordWrap(True)
    audio_route.hide()
    side.addWidget(audio_route)

    # Recessed monospace telemetry footer
    tele_panel = QFrame()
    tele_panel.setObjectName("telemetry-panel")
    tele_lay = QVBoxLayout(tele_panel)
    tele_lay.setContentsMargins(10, 8, 10, 8)
    tele_lay.setSpacing(2)
    tele = QLabel("Initializing telemetry…")
    tele.setObjectName("telemetry-text")
    tele.setWordWrap(True)
    tele_lay.addWidget(tele)
    side.addWidget(tele_panel)

    def open_settings():
        from app.ui.settings_dialog import SettingsDialog
        config = dict(settings())
        config["conversation"] = {"backend": co.chat.backend}
        def apply(backend, model, url):
            co.set_conversation(backend, model, url)
            win.setWindowTitle("K.A.T.E. — Merkle-PMM" if backend == "pmm" else "K.A.T.E.")
            backend_badge.setText(backend.upper())
            mind_button.setEnabled(backend == "pmm")
        SettingsDialog(config, apply, win).exec()

    def open_mind_inspector():
        from PySide6.QtWidgets import QDialog
        dlg = QDialog(win)
        dlg.setWindowTitle("K.A.T.E. — Merkle-MemeGraph Mind Inspector")
        dlg.resize(720, 560)
        vlay = QVBoxLayout(dlg)
        vlay.setContentsMargins(18, 16, 18, 16)
        vlay.setSpacing(12)
        hdr = QLabel("Merkle-MemeGraph Mind Inspector")
        hdr.setObjectName("brand-title")
        sub = QLabel("Cryptographically verified causal memory, reflections, and governed identity state.")
        sub.setObjectName("muted-meta")
        vlay.addWidget(hdr)
        vlay.addWidget(sub)
        view = QTextEdit(readOnly=True)
        view.setObjectName("mind-view")
        view.setPlainText(co.chat.mind_report())
        vlay.addWidget(view, stretch=1)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        refresh_btn = QPushButton("Verify & Refresh")
        refresh_btn.setObjectName("primary-button")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn = QPushButton("Close")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.clicked.connect(lambda: view.setPlainText(co.chat.mind_report()))
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(refresh_btn)
        btn_row.addWidget(close_btn)
        vlay.addLayout(btn_row)
        dlg.exec()

    settings_button.clicked.connect(open_settings)
    mind_button.clicked.connect(open_mind_inspector)
    mind_button.setEnabled(co.chat.backend == "pmm")
    lay = QHBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(img, stretch=3)
    lay.addWidget(sidew)
    c = QWidget()
    c.setLayout(lay)
    win.setCentralWidget(c)
    shown = ()

    def do_text():
        text = entry.text().strip()
        if text and co.submit_turn(text):
            entry.clear()

    send.clicked.connect(do_text)
    entry.returnPressed.connect(do_text)

    def on_test_mic():
        if co.audio is None:
            co.transcript.append(("sys", "audio not ready yet"))
            return
        lvl = co.audio.input_level(1.0)
        msg = "mic level %.4f (device %s)" % (lvl, co.audio._in_device)
        co.transcript.append(("sys", msg))
        LOG.info("%s", msg)

    def on_test_speaker():
        if co.audio is None:
            co.transcript.append(("sys", "audio not ready yet"))
            return
        import numpy as np
        sr = co.audio.out_sr
        t = np.arange(int(sr * 0.5)) / sr
        tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        try:
            with co._lock:
                if co.state != "listening":
                    return
                playback = co.audio.play_array(tone, sr)
        except RuntimeError as exc:
            co.transcript.append(("sys", "speaker test: %s" % exc))
            return
        co.transcript.append(("sys", "speaker test: 440 Hz tone queued"))
        LOG.info("speaker test queued")
        QTimer.singleShot(1200, lambda: co.transcript.append(
            ("sys", "speaker test: played %d frames" % playback.consumed)))

    testmic.clicked.connect(on_test_mic)
    testspk.clicked.connect(on_test_speaker)

    timer = QTimer(win)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(8)
    last_frame = last_size = last_status = None
    last_cam_poll = 0.0
    last_cam_key = None
    cam_reader: PreviewFrameReader | None = None
    cam_reader_path = None
    last_shm_seq = 0
    last_shm_size = None

    def _close_cam_reader():
        nonlocal cam_reader, cam_reader_path, last_shm_seq, last_shm_size
        if cam_reader is not None:
            cam_reader.close()
            cam_reader = None
        cam_reader_path = None
        last_shm_seq = 0
        last_shm_size = None

    def _on_preview_toggled(checked):
        nonlocal last_cam_key, last_shm_seq, last_shm_size
        if not checked:
            last_cam_key = None
            last_shm_seq = 0
            last_shm_size = None
            img.set_webcam_pixmap(None)

    show_webcam_preview.toggled.connect(_on_preview_toggled)

    def tick():
        nonlocal shown, last_frame, last_size, last_status, last_cam_poll, last_cam_key
        nonlocal cam_reader, cam_reader_path, last_shm_seq, last_shm_size
        if co.audio_status != "closed" and audio_route.text() != co.audio_status:
            audio_route.setText(co.audio_status)
            audio_route.setVisible(bool(co.audio_status))
        with co._lock:
            messages = tuple(co.transcript)
        if messages != shown:
            hist.setHtml(format_transcript_html(messages))
            hist.verticalScrollBar().setValue(hist.verticalScrollBar().maximum())
            shown = messages
        co.service_voice()
        co.start_playback(wait_for_paint=img.isVisible() and not win.isMinimized())
        frame, mode, _ = co.current_frame()
        if mode == "speaking":
            profile.tick(co._last_idx, co._turn.player.request.consumed)
        size = img.size()
        if frame is not None and (frame is not last_frame or size != last_size):
            last_frame, last_size = frame, size
            h, w, _ = frame.shape
            start = profile.now()
            image = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            if mode == "speaking":
                start = profile.record("qimage_wrap", start)
            image = image.copy()
            if mode == "speaking":
                start = profile.record("qimage_copy", start)
            pixmap = QPixmap.fromImage(image)
            if mode == "speaking":
                start = profile.record("pixmap_conversion", start)
            pixmap = pixmap.scaled(img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
            if mode == "speaking":
                start = profile.record("smooth_scale", start)
            img.candidate = co._candidate
            img.setPixmap(pixmap)
            if mode == "speaking":
                profile.record("widget_submit", start)
                if profile.enabled:
                    profile.submitted(co._last_idx, co._turn.player.pos())
                co.mark_presented()
        if co.vision is not None and show_webcam_preview.isChecked():
            _, _, pip_w, pip_h = pip_rect(size.width(), size.height())
            shm_path = co.vision.preview_shm_path()
            if shm_path is not None and pip_w > 0 and pip_h > 0:
                if cam_reader is None or cam_reader_path != shm_path:
                    _close_cam_reader()
                    cam_reader = PreviewFrameReader(shm_path)
                    cam_reader_path = shm_path
                req_seq = 0 if last_shm_size != (pip_w, pip_h) else last_shm_seq
                seq, rgb = cam_reader.read_latest(last_seq=req_seq)
                if rgb is not None:
                    cam_pix = preview_pixmap_from_rgb(rgb, pip_w, pip_h)
                    if cam_pix is not None:
                        last_shm_seq = seq
                        last_shm_size = (pip_w, pip_h)
                        img.set_webcam_pixmap(cam_pix)
            else:
                if cam_reader is not None:
                    _close_cam_reader()
                    img.set_webcam_pixmap(None)
                now_mono = time.monotonic()
                if (now_mono - last_cam_poll) >= 0.08:
                    last_cam_poll = now_mono
                    cam_path = co.vision.preview_image_path()
                    if cam_path is None:
                        if last_cam_key is not None:
                            last_cam_key = None
                            img.set_webcam_pixmap(None)
                    elif pip_w > 0 and pip_h > 0:
                        try:
                            st = cam_path.stat()
                            cam_key = (str(cam_path), st.st_mtime_ns, st.st_size, pip_w, pip_h)
                        except OSError:
                            cam_key = None
                        if cam_key is not None and cam_key != last_cam_key:
                            cam_pix = prepare_webcam_pixmap(cam_path, pip_w, pip_h, mirror=True)
                            if cam_pix is not None:
                                last_cam_key = cam_key
                                img.set_webcam_pixmap(cam_pix)
        elif last_cam_key is not None or last_shm_seq != 0:
            last_cam_key = None
            last_shm_seq = 0
            last_shm_size = None
            img.set_webcam_pixmap(None)
        availability = co.state == "listening"
        label = "hearing you" if co.voice_provisional else mode
        gnm_status = co.vision.status_text() if co.vision is not None else "off"
        mind_status = co.chat.mind_status()
        status = (availability, label, co._tele, co.dropped,
                  co.turn_latencies[-1] if co.turn_latencies else None, gnm_status, mind_status)
        if status != last_status:
            last_status = status
            for control in (send, testspk):
                control.setEnabled(availability)
            badge = state_badge_spec(label)
            state.setText(badge["text"])
            state_dot.setStyleSheet(f"background:{badge['dot']}; border-radius:4px;")
            t = co._tele
            onset = f"{status[4]:.2f}s" if status[4] is not None else "—"
            line1 = f"CPU {t['cpu']:.1f}% · RAM {t['ram']}M · VRAM {t['vram']}M · {onset}"
            if co.dropped:
                line1 += f" · skip {co.dropped}"
            lines = [line1, f"GNM: {gnm_status}"]
            if mind_status:
                lines.append(f"Mind: {mind_status}")
            tele.setText("\n".join(lines))

    timer.timeout.connect(tick)
    timer.start()
    refs["timer"] = timer
    LOG.info("ui shown, event loop starting")

    def keys(e):  # installed as MainWin.keyPressEvent below (real override, not instance attr)
        if e.key() == Qt.Key.Key_P:
            sidew.hide()
            win.showFullScreen()
        elif e.key() == Qt.Key.Key_Escape and not sidew.isVisible():
            win.showNormal()
            sidew.show()
        elif e.key() == Qt.Key.Key_Escape:
            co.cancel_turn()

    refs["keys"] = keys
    win.resize(1160, 680)
    win.show()
    LOG.info("window shown; loading heavy systems in background")

    co.start()
    rc = app.exec()
    _close_cam_reader()
    co.shutdown()
    sys.exit(rc)


if __name__ == "__main__":
    try:
        settings()
    except ValueError as error:
        sys.exit(str(error))
    if not {"--selftest", "--check-mic"}.intersection(sys.argv):
        from scripts.doctor import check_runtime

        try:
            check_runtime()
        except (OSError, ValueError) as error:
            sys.exit(f"Kate cannot launch. {error}")
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    elif "--check-mic" in sys.argv:
        sys.exit(check_mic())
    elif "--scripted-turn" in sys.argv:
        i = sys.argv.index("--scripted-turn")
        sys.exit(scripted_turn(sys.argv[i + 1] if i + 1 < len(sys.argv) else "Hello there"))
    else:
        main_ui()
