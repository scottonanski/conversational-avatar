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
        self._portrait_cache_sig = None
        self._fa_offloaded = False

    def _release_idle_face_alignment(self) -> None:
        """Free face_alignment's CUDA weights once the portrait crop is cached (~200 MB VRAM saved)."""
        if getattr(self, "_fa_offloaded", False):
            return
        dp = getattr(self.agent, "data_processor", None)
        if dp is None or not getattr(dp, "_ref_image_cache", None):
            return
        fa = getattr(dp, "fa", None)
        if fa is None:
            self._fa_offloaded = True
            return
        try:
            import torch
            for attr in ("face_alignment_net", "depth_prediciton_net"):
                mod = getattr(fa, attr, None)
                if mod is not None and hasattr(mod, "to"):
                    mod.to("cpu")
            det = getattr(fa, "face_detector", None)
            det_net = getattr(det, "face_detector", None)
            if det_net is not None and hasattr(det_net, "to"):
                det_net.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._fa_offloaded = True
        except Exception:
            pass

    def render_frames(self, audio_path, *, limit, cancel, emo="S2E", seed=15, nfe=None, carry=None,
                      track_motion=False, a_cfg_scale=None, e_cfg_scale=None,
                      on_frames=None, on_track_ready=None, prev_emo=None, loop_target_tail=None,
                      recorded_motion_override=None, recorded_motion_delta=None,
                      reconcile_entry_carry=None, entry_mouth_projector=None):
        """Return frames, timing and either final tails or an indexed motion track.

        When `on_frames(index, batch)` is supplied, decoded uint8 RGB batches are delivered
        strictly in presentation order as soon as they finish on GPU, allowing playback to
        begin safely from a small prebuffer instead of blocking for the entire segment.
        """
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

            self.model._carry_state = carry
            self.model._prev_emo_vec = prev_emo
            self.model._loop_target_tail = loop_target_tail
            self.model._recorded_motion_override = recorded_motion_override
            self.model._recorded_motion_delta = recorded_motion_delta
            self.model._reconcile_entry_carry = reconcile_entry_carry
            self.model._entry_mouth_projector = entry_mouth_projector
            chunks = [] if track_motion else None
            self.model._motion_chunks = chunks
            live_track = MotionTrack(chunks) if track_motion else None
            if on_track_ready is not None and live_track is not None:
                on_track_ready(live_track)

            ref_file = portrait_path()
            try:
                ref_sig = (str(ref_file), ref_file.stat().st_mtime_ns)
            except OSError:
                ref_sig = None
            self.model._ref_cache_key = ref_sig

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
                    copied = []
                    for offset, frame in enumerate(batch):
                        slot = index + offset
                        if slot in frames:
                            error = "renderer repeated frame %d" % slot
                            return
                        arr = np.asarray(frame).copy()
                        frames[slot] = arr
                        copied.append(arr)
                    if on_frames is not None and copied:
                        on_frames(index, copied)

            # Lazily restore the Wav2Vec2 emotion classifier to CUDA only if S2E is requested.
            if isinstance(emo, str) and emo.upper() == "S2E":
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
                    res_video_path=None, ref_path=str(ref_file), audio_path=str(audio_path),
                    a_cfg_scale=a_cfg_scale, e_cfg_scale=e_cfg_scale,
                    emo=emo, nfe=nfe, seed=seed, verbose=False, dispatcher=tap,
                )
            finally:
                self.model._motion_chunks = None
                self.model._ref_cache_key = None
                self.model._prev_emo_vec = None
                self.model._loop_target_tail = None
                self.model._recorded_motion_override = None
                self.model._recorded_motion_delta = None
                self.model._reconcile_entry_carry = None
                self.model._entry_mouth_projector = None
                tap.shutdown(timeout=10)
            if cancel.is_set():
                raise CancelledError()
            if error or first is None or sorted(frames) != list(range(limit)):
                self.dropped += 1
                raise RuntimeError(error or "renderer produced missing frames")
            self._release_idle_face_alignment()
            self.vram_peak = max(self.vram_peak, self._poll_vram())
            # Keep PyTorch allocator from encroaching on Ollama's VRAM headroom on 10 GB GPUs.
            try:
                import torch
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    free_b, _ = torch.cuda.mem_get_info()
                    if free_b < 1400 * 1024 * 1024:
                        torch.cuda.empty_cache()
            except Exception:
                pass
            return ([frames[i] for i in range(limit)], first,
                    time.perf_counter() - start,
                    live_track if track_motion else self.model._last_tails)
        finally:
            frames.clear()
            self.lock.release()

    @staticmethod
    def _poll_vram():
        """Fast GPU VRAM query (~0.025 ms via CUDA driver, zero nvidia-smi subprocess fork)."""
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                free_b, total_b = torch.cuda.mem_get_info()
                return int((total_b - free_b) // (1024 * 1024))
        except Exception:
            pass
        return 0
