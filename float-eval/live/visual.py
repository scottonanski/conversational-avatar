"""Visual — resident FLOAT Fast with persistent motion state.

One StatefulFLOAT agent lives for the whole session. Every request
(speaking audio, silence listening, silence thinking) carries the previous
request's motion tails, so the timeline never restarts. Frames stream into
a timestamped queue; the coordinator displays by presentation time.

No reentrancy: one inference at a time (call from a worker thread).
"""
import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "fast-float"))
SOULX = Path("/home/scott/Development/facial-animation-research/soulx-flashhead")
PORTRAIT = SOULX / "assets_portrait.png"


class VisualEngine:
    def __init__(self, ckpt_dir=None):
        from fast_float.core.inference_optimized import OptimizedInferenceAgent
        from fast_float.core.options import InferenceOptions
        from stateful_float import build_stateful
        ckpt = Path(ckpt_dir or BASE / "checkpoints")
        opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
        opt.rank, opt.ngpus = 0, 1
        opt.ckpt_path = str(ckpt / "float.pth")
        opt.wav2vec_model_path = str(ckpt / "wav2vec2-base-960h")
        opt.audio2emotion_path = str(ckpt / "wav2vec-english-speech-emotion-recognition")
        opt.optimization_mode = "none"
        opt.video_encoder = None
        agent = OptimizedInferenceAgent(opt)
        st = build_stateful(opt, str(ckpt / "float.pth"))
        agent.G = agent.G_opt = st
        # Single residency: the stock model is now unreferenced dead weight.
        # Collect it and return its blocks to the driver immediately.
        import gc
        import torch
        vram_dual = self._poll_vram()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.vram_dual_mb = vram_dual
        self.vram_single_mb = self._poll_vram()
        self.agent = agent
        self.model = st
        self.carry = None
        self.lock = threading.Lock()
        self.q = queue.Queue(maxsize=400)
        self.vram_peak = 0
        self.dropped = 0
        # Direct per-tag frame store, filled synchronously by the dispatch
        # hook (fast dict-append under lock, never blocks the renderer).
        # No pump thread, no handoff queue: fewer moving parts, no orphans.
        self._demux = {}
        self._demuxlock = threading.Lock()

    def _tap(self, tag):
        from fast_float.streaming.dispatcher import FrameDispatcher
        eng = self

        class T(FrameDispatcher):
            def __init__(t):
                super().__init__()
                t.t0 = time.perf_counter()
                t.tag = tag

            def dispatch(t, idx, frames, pts_ms):
                # Synchronous dict-append: fast, non-blocking, lossless.
                # Runs on the pipeline's deliver thread; keep it trivial.
                arr = np.asarray(frames)
                try:
                    with eng._demuxlock:
                        buf = eng._demux.setdefault(t.tag, [])
                        for j in range(arr.shape[0]):
                            buf.append((idx + j, arr[j].copy()))
                except Exception as e:
                    eng.dropped += 1
        return T()

    def render(self, audio_path, emo="S2E", seed=15, tag="utt", nfe=10):
        """Blocking; streams frames into self.q. Returns (n_frames, ttff_s, wall_s)."""
        import subprocess
        with self.lock:
            if self.carry is not None:
                self.model._carry_state = self.carry
            tap = self._tap(tag)
            t0 = time.perf_counter()
            first = {}
            orig = tap.dispatch

            def timed_dispatch(idx, frames, pts_ms):
                if "t" not in first:
                    first["t"] = time.perf_counter()
                return orig(idx, frames, pts_ms)
            tap.dispatch = timed_dispatch
            n = [0]
            import fast_float.streaming.dispatcher as _d
            self.vram_peak = max(self.vram_peak, self._poll_vram())
            try:
                self.agent.run_inference(res_video_path=None, ref_path=str(PORTRAIT),
                                         audio_path=str(audio_path), emo=emo, nfe=nfe,
                                         seed=seed, verbose=False, dispatcher=tap)
            finally:
                try:
                    tap.shutdown(timeout=10)
                except Exception as e:
                    print("TAP-SHUTDOWN:", repr(e), flush=True)
            self.carry = self.model._last_tails
            self.vram_peak = max(self.vram_peak, self._poll_vram())
            wall = time.perf_counter() - t0
            return tag, first.get("t", t0) - t0, wall

    def silence(self, seconds=1.0, sr=16000):
        import soundfile as sf
        p = Path("/tmp/live_silence_%d.wav" % int(seconds * 10))
        if not p.exists():
            sf.write(str(p), np.zeros(int(seconds * sr), np.float32), sr)
        return self.render(p, emo="S2E", tag="silence")

    @staticmethod
    def _poll_vram():
        try:
            import subprocess as sp
            o = sp.run(["nvidia-smi", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True,
                       text=True, timeout=5).stdout.strip()
            return int(o.split()[0])
        except Exception:
            return 0
