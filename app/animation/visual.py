"""Visual — resident FLOAT Fast with persistent motion state.

One StatefulFLOAT agent lives for the whole session. Every request
(speaking audio, silence listening, silence thinking) carries the previous
request's motion tails, so the timeline never restarts. Each render owns a bounded frame collection and returns it to its caller.

No reentrancy: one inference at a time (call from a worker thread).
"""
import argparse
from concurrent.futures import CancelledError
import sys
import threading
import time
from pathlib import Path

import numpy as np

from app.config import ROOT, settings

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "third_party/fast-float"))
def portrait_path():
    return ROOT / settings()["animation"]["portrait"]


PORTRAIT = ROOT / "assets/portrait.png"


class MotionTrack:
    """Recover the sampler history at any emitted frame in a request."""

    def __init__(self, chunks):
        self.chunks = chunks

    def at(self, index):
        for first, history, motion, audio in reversed(self.chunks):
            if first <= index:
                offset = index - first + 1
                end = offset + history
                if end <= motion.shape[1]:
                    return {"prev_x": motion[:, offset:end].contiguous(),
                            "prev_wa": audio[:, offset:end].contiguous(),
                            "seam": motion[:, end - 2:end].contiguous()}
                break
        raise IndexError(index)


class VisualEngine:
    def __init__(self, ckpt_dir=None):
        import torch
        from fast_float.core.data_processor import DataProcessor
        from fast_float.core.inference_optimized import OptimizedInferenceAgent
        from fast_float.core.options import InferenceOptions
        from app.animation.encoder_startup import verify_encoder_startup
        from app.animation.stateful_float import build_stateful

        class StatefulInferenceAgent(OptimizedInferenceAgent):
            def __init__(self, opt):
                # Keep K.A.T.E.'s existing CPU checkpoint and decoder setup
                # order while reusing Fast-FLOAT's inference and dispatch.
                self.opt = opt
                self.rank = opt.rank
                self.optimization_mode = opt.optimization_mode
                self.use_fp16 = getattr(opt, "use_fp16", False)
                self.use_amp_fp16 = bool(self.use_fp16 and torch.cuda.is_available())
                self.data_processor = DataProcessor(opt)
                self.G = self.G_opt = build_stateful(opt, opt.ckpt_path)

        anim_cfg = settings()["animation"]
        ckpt = Path(ckpt_dir or BASE / "models/float")
        opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
        opt.rank, opt.ngpus = 0, 1
        opt.ckpt_path = str(ckpt / "float.pth")
        opt.wav2vec_model_path = str(ckpt / "wav2vec2-base-960h")
        opt.audio2emotion_path = str(ckpt / "wav2vec-english-speech-emotion-recognition")
        opt.optimization_mode = "none"
        opt.use_fp16 = bool(anim_cfg.get("use_fp16", True))
        opt.video_encoder = None
        # Fast-FLOAT uses the torch hub cache for its face detector and landmarks.
        torch.hub.set_dir(str(ROOT / "models/face-alignment"))
        with verify_encoder_startup(opt) as verify:
            self.agent = StatefulInferenceAgent(opt)
            self.model = self.agent.G
            verify(self.model)
        # When reply-tone + GNM emotion conditioning is active, offload the 1.2 GB
        # audio-only Wav2Vec2 emotion classifier to CPU to free GPU VRAM for Ollama.
        emotion_mode = anim_cfg.get("emotion_mode", "tone_gnm")
        if emotion_mode != "s2e" and getattr(self.model, "emotion_encoder", None) is not None:
            self.model.emotion_encoder.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"[K.A.T.E.] StatefulFLOAT initialized (fp16={opt.use_fp16}, emo_mode={emotion_mode}).", flush=True)
        self.vram_at_startup_mb = self._poll_vram()
        self.lock = threading.Lock()
        self.vram_peak = 0
        self.dropped = 0

    def render_frames(self, audio_path, *, limit, cancel, emo="S2E", seed=15, nfe=None, carry=None,
                      track_motion=False, a_cfg_scale=None, e_cfg_scale=None):
        """Return frames, timing and either final tails or an indexed motion track."""
        from fast_float.streaming.dispatcher import FrameDispatcher

        anim_cfg = settings()["animation"]
        if nfe is None:
            nfe = anim_cfg["sampling_steps"]
        if a_cfg_scale is None:
            a_cfg_scale = anim_cfg.get("a_cfg_scale", 2.0)
        if e_cfg_scale is None:
            e_cfg_scale = anim_cfg.get("e_cfg_scale", 1.0)

        while not cancel.is_set():
            if self.lock.acquire(timeout=0.05):
                break
        else:
            raise CancelledError()
        # Tap's closure keeps this dict alive until a full garbage collection, so it is
        # emptied on every exit path (return, cancel, error). Otherwise each reply's
        # frame copies accumulate in RAM between collections.
        frames = {}
        try:
            if cancel.is_set():
                raise CancelledError()
            start = time.perf_counter()
            first = None
            error = None

            class Tap(FrameDispatcher):
                def dispatch(self, index, batch, pts_ms):
                    nonlocal first, error
                    if cancel.is_set():
                        self.stop()
                        return
                    if error is not None:
                        return
                    if first is None:
                        first = time.perf_counter() - start
                    if index < 0 or index + len(batch) > limit:
                        error = "renderer exceeded the request's frame budget"
                        return
                    for offset, frame in enumerate(batch):
                        slot = index + offset
                        if slot in frames:
                            error = "renderer repeated frame %d" % slot
                            return
                        frames[slot] = np.asarray(frame).copy()

            self.model._carry_state = carry
            chunks = [] if track_motion else None
            self.model._motion_chunks = chunks
            # Lazily restore the Wav2Vec2 emotion classifier to CUDA only if S2E is requested.
            if str(emo).upper() == "S2E":
                emo_enc = getattr(self.model, "emotion_encoder", None)
                if emo_enc is not None:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            first_param = next(emo_enc.parameters(), None)
                            if first_param is not None and first_param.device.type != "cuda":
                                emo_enc.to(f"cuda:{getattr(self.agent, 'rank', 0)}")
                    except Exception:
                        pass
            tap = Tap()
            try:
                self.agent.run_inference(
                    res_video_path=None, ref_path=str(portrait_path()), audio_path=str(audio_path),
                    a_cfg_scale=a_cfg_scale, e_cfg_scale=e_cfg_scale,
                    emo=emo, nfe=nfe, seed=seed, verbose=False, dispatcher=tap,
                )
            finally:
                self.model._motion_chunks = None
                tap.shutdown(timeout=10)
            if cancel.is_set():
                raise CancelledError()
            if error or first is None or sorted(frames) != list(range(limit)):
                self.dropped += 1
                raise RuntimeError(error or "renderer produced missing frames")
            self.vram_peak = max(self.vram_peak, self._poll_vram())
            return ([frames[i] for i in range(limit)], first,
                    time.perf_counter() - start,
                    MotionTrack(chunks) if track_motion else self.model._last_tails)
        finally:
            frames.clear()
            self.lock.release()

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
