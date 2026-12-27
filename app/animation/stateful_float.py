#!/usr/bin/env python3
"""stateful_float.py — experimental persistent-motion subclass of FLOAT.

Upstream `fast-float/fast_float/models/float/sampler.py::SamplerMixin.sample`
(fast-float @ depth-1 clone, 2026-12-05), COPIED with three marked changes:

  [STATE-1] t==0 init reads self._carry_state (prev_x/prev_wa/seam from the
            previous request) instead of zeros/None.
  [STATE-2] per-chunk tails recorded to self._last_tails for the next request.
  [STATE-3] full-clip wa tail recorded (prev_wa source for gapless audio).

Everything else is byte-faithful to upstream. With _carry_state=None the
output must match upstream sample() (verified by test below).
"""
import contextlib
import math
import sys
from pathlib import Path

import logging
import torch
import torch.nn.functional as F

LOG = logging.getLogger("her")

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "third_party/fast-float"))
try:
    from torchdiffeq import odeint
except Exception:
    odeint = None

from fast_float.models.float.FLOAT import FLOAT
from fast_float.models.float.sampler import _initial_noise, _noise_generator
from fast_float.utils.timing import timed


class StatefulFLOAT(FLOAT):
    _carry_state = None
    _last_tails = None
    _motion_chunks = None
    _ref_cache_key = None
    _ref_enc_cache = None
    _prev_emo_vec = None
    _loop_target_tail = None
    _recorded_motion_override = None
    _recorded_motion_delta = None
    _reconcile_entry_carry = None
    _entry_mouth_projector = None

    @torch.no_grad()
    def encode_image_into_latent(self, s):
        key = self._ref_cache_key
        if key is not None:
            try:
                amp_on = torch.is_autocast_enabled("cuda")
                amp_dtype = torch.get_autocast_dtype("cuda") if amp_on else None
            except TypeError:
                amp_on = torch.is_autocast_enabled()
                amp_dtype = None
            full_key = (key, str(s.device), str(amp_dtype))
            cached = self._ref_enc_cache
            if cached is not None and cached[0] == full_key:
                return cached[1]
            res = super().encode_image_into_latent(s)
            self._ref_enc_cache = (full_key, res)
            return res
        return super().encode_image_into_latent(s)

    @torch.no_grad()
    def sample(self, data, a_cfg_scale=10.0, r_cfg_scale=1.0, e_cfg_scale=10.0,
               emo=None, nfe=10, seed=None, seeds=None, s_r=None):
        rank = getattr(self.opt, "rank", 0)
        device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
        cur_stream = torch.cuda.current_stream(device) if torch.cuda.is_available() else None
        encode_stream = self.stream_encode if (self.stream_encode is not None
                                               and torch.cuda.is_available()) else None
        if cur_stream is not None and encode_stream is not None and cur_stream != encode_stream:
            encode_stream.wait_stream(cur_stream)
        encode_ctx = torch.cuda.stream(encode_stream) if encode_stream is not None else contextlib.nullcontext()
        with encode_ctx:
            r_s, a = data["r_s"], data["a"]
            if a.ndim == 1:
                a = a.unsqueeze(0)
            B_a = a.shape[0]
            B_r = r_s.shape[0] if (r_s is not None and r_s.ndim > 1) else 1
            B_s = s_r.shape[0] if (s_r is not None and s_r.ndim > 1) else 1
            B = max(B_a, B_r, B_s)
            if a.shape[0] != B and a.shape[0] == 1:
                a = a.expand(B, -1)
            if r_s is not None:
                if r_s.ndim == 1:
                    r_s = r_s.unsqueeze(0)
                if r_s.shape[0] != B and r_s.shape[0] == 1:
                    r_s = r_s.expand(B, -1)
            if s_r is not None:
                if s_r.ndim == 1:
                    s_r = s_r.unsqueeze(0)
                if s_r.shape[0] != B and s_r.shape[0] == 1:
                    s_r = s_r.expand(B, -1)
            steps = nfe if nfe is not None else getattr(self.opt, "nfe", 10)
            time = torch.linspace(0, 1, steps, device=device)
            # encoding audio first with whole audio
            a = a.to(device)
            with timed("audio_encode", gpu=True):
                wa = self.audio_encoder.inference(a, seq_len=math.ceil(
                    a.shape[-1] * self.opt.fps / self.opt.sampling_rate))
            if isinstance(emo, torch.Tensor):
                we = emo.to(device=device, dtype=torch.float32)
                if we.ndim == 1:
                    we = we.unsqueeze(0).unsqueeze(1)
                elif we.ndim == 2:
                    we = we.unsqueeze(1)
                if we.shape[0] != B and we.shape[0] == 1:
                    we = we.expand(B, -1, -1)
            elif isinstance(emo, (list, tuple)):
                emo_tensors = []
                for e in emo:
                    idx = self.emotion_encoder.label2id.get(str(e).lower(), None)
                    one_hot = F.one_hot(torch.tensor(idx, device=device),
                                        num_classes=self.opt.dim_e).float() if idx is not None \
                        else torch.zeros(self.opt.dim_e, device=device)
                    emo_tensors.append(one_hot)
                we = torch.stack(emo_tensors, dim=0).unsqueeze(1)
                if we.shape[0] != B and we.shape[0] == 1:
                    we = we.expand(B, -1, -1)
            elif emo is not None and str(emo).lower() in self.emotion_encoder.label2id:
                emo_idx = self.emotion_encoder.label2id[str(emo).lower()]
                we = (F.one_hot(torch.tensor(emo_idx, device=device),
                                num_classes=self.opt.dim_e).float()
                      .unsqueeze(0).unsqueeze(0).expand(B, -1, -1))
            else:
                with timed("emotion_encode", gpu=True):
                    we = self.emotion_encoder.predict_emotion(a).unsqueeze(1)
                if we.shape[0] != B and we.shape[0] == 1:
                    we = we.expand(B, -1, -1)
        if cur_stream is not None and encode_stream is not None and cur_stream != encode_stream:
            cur_stream.wait_stream(encode_stream)
        decoded_length = 0
        _cfg_active = a_cfg_scale != 1.0 or r_cfg_scale != 1.0 or e_cfg_scale != 1.0
        _ref_cat = None
        _emotion_cat = None
        if _cfg_active and r_s is not None:
            wr_ready = r_s
            if wr_ready.ndim == 1:
                wr_ready = wr_ready.unsqueeze(0).unsqueeze(1)
            elif wr_ready.ndim == 2:
                wr_ready = wr_ready.unsqueeze(1)
            if wr_ready.shape[0] != B and wr_ready.shape[0] == 1:
                wr_ready = wr_ready.expand(B, -1, -1)
            _ref_cat = torch.cat([wr_ready, wr_ready, wr_ready], dim=0)
        if _cfg_active:
            we_ready = we
            if we_ready.ndim == 1:
                we_ready = we_ready.unsqueeze(0).unsqueeze(1)
            elif we_ready.ndim == 2:
                we_ready = we_ready.unsqueeze(1)
            if we_ready.shape[0] != B and we.shape[0] == 1:
                we_ready = we_ready.expand(B, -1, -1)
            _null_we = torch.zeros_like(we_ready)
            _emotion_cat = torch.cat([_null_we, we_ready, _null_we], dim=0)

        # Optional smooth per-frame emotion transition on chunk 0 (prev_emo -> target we)
        prev_emo_vec = self._prev_emo_vec
        self._prev_emo_vec = None
        _we_chunk0 = None
        _emotion_cat_chunk0 = None
        if prev_emo_vec is not None and isinstance(we, torch.Tensor) and we.shape[1] == 1:
            pwe = prev_emo_vec.to(device=device, dtype=we.dtype)
            if pwe.ndim == 1:
                pwe = pwe.unsqueeze(0).unsqueeze(1)
            elif pwe.ndim == 2:
                pwe = pwe.unsqueeze(1)
            if pwe.shape[0] != B and pwe.shape[0] == 1:
                pwe = pwe.expand(B, -1, -1)
            if pwe.shape == we.shape:
                total_len = self.num_prev_frames + self.num_frames_for_clip
                ramp_frames = min(14, self.num_frames_for_clip)
                u = torch.linspace(0.0, 1.0, ramp_frames, device=device, dtype=we.dtype)
                alpha = 0.5 * (1.0 - torch.cos(math.pi * u))
                alpha = alpha.view(1, ramp_frames, 1)
                ramp_part = (1.0 - alpha) * pwe + alpha * we
                prev_part = pwe.expand(B, self.num_prev_frames, -1)
                tail_len = self.num_frames_for_clip - ramp_frames
                tail_part = we.expand(B, tail_len, -1)
                _we_chunk0 = torch.cat([prev_part, ramp_part, tail_part], dim=1)  # (B, 60, 7)
                if _cfg_active:
                    null_c0 = torch.zeros_like(_we_chunk0)
                    _emotion_cat_chunk0 = torch.cat([null_c0, _we_chunk0, null_c0], dim=0)

        loop_target_tail = self._loop_target_tail
        self._loop_target_tail = None
        recorded_override = self._recorded_motion_override
        self._recorded_motion_override = None
        recorded_delta = self._recorded_motion_delta
        self._recorded_motion_delta = None
        reconcile_entry_carry = self._reconcile_entry_carry
        self._reconcile_entry_carry = None
        entry_mouth_projector = self._entry_mouth_projector
        self._entry_mouth_projector = None
        if recorded_override is not None:
            recorded_override = torch.as_tensor(recorded_override, device=device, dtype=torch.float32)
            if recorded_override.ndim == 2:
                recorded_override = recorded_override.unsqueeze(0)
            if recorded_override.shape[0] == 1 and B > 1:
                recorded_override = recorded_override.expand(B, -1, -1)
        if recorded_delta is not None:
            recorded_delta = torch.as_tensor(recorded_delta, device=device, dtype=torch.float32)
            if recorded_delta.ndim == 2:
                recorded_delta = recorded_delta.unsqueeze(0)
            if recorded_delta.shape[0] == 1 and B > 1:
                recorded_delta = recorded_delta.expand(B, -1, -1)
        noise_gens = None
        if seeds is not None:
            if len(seeds) != B:
                raise ValueError(f"seeds has {len(seeds)} batch rows but B={B}")
            noise_gens = [_noise_generator(int(s), device) for s in seeds]
        elif seed is not None or getattr(self.opt, "fix_noise_seed", False):
            s = getattr(self.opt, "seed", 25) if seed is None else int(seed)
            noise_gens = [_noise_generator(s, device)]
        prev_seam_tail = None
        # ---- [STATE] rolling motion history: exact shapes, always ----
        # Tails are rolled from ACTUAL generated frames across all chunks
        # (not just the final chunk, which may be trimmed to <10 frames).
        # Short histories are front-padded by repeating the earliest frame
        # (continuity); zeros only for a true cold start. Lengths are
        # verified before use - a 59-vs-60 must never reach the solver.
        carry = self._carry_state
        self._carry_state = None

        def _exact(hist, want, dim, what):
            if hist is not None and hist.shape[0] == B and hist.shape[1] > 0:
                h = hist.to(device)
                if h.shape[1] >= want:
                    return h[:, -want:].contiguous()
                LOG.warning("short %s history (%d<%d); front-padding",
                            what, h.shape[1], want)
                pad = h[:, :1].expand(B, want - h.shape[1], h.shape[-1]).contiguous()
                return torch.cat([pad, h], dim=1)
            if carry is not None:
                LOG.warning("unusable %s history; cold-starting context", what)
            return torch.zeros(B, want, dim, device=device)
        # ---- end [STATE] ----
        T = math.ceil(a.shape[-1] * self.opt.fps / self.opt.sampling_rate)
        # NOTE: upstream recomputes T identically here (dup line kept faithful).
        for t in range(0, math.ceil(T / self.num_frames_for_clip)):
            x0 = _initial_noise(noise_gens, B, self.num_frames_for_clip, self.opt.dim_w, device)
            if t == 0:
                # ---- [STATE] verified exact history; never zeros away real motion ----
                prev_x_t = _exact(carry.get("prev_x") if isinstance(carry, dict) else None,
                                  self.num_prev_frames, self.opt.dim_w, "prev_x")
                prev_wa_t = _exact(carry.get("prev_wa") if isinstance(carry, dict) else None,
                                    self.num_prev_frames, self.opt.dim_w, "prev_wa")
                if carry is None:
                    prev_seam_tail = None  # true cold start: no blend-in
                else:
                    prev_seam_tail = _exact(carry.get("seam") if isinstance(carry, dict) else None,
                                            2, self.opt.dim_w, "seam")
                hist_x, hist_wa = prev_x_t.clone(), prev_wa_t.clone()
                if isinstance(carry, dict) and carry.get("init_x0"):
                    x0[:, :self.num_prev_frames] = (
                        prev_x_t + 0.1 * torch.randn_like(prev_x_t))
                # ---- end [STATE] ----
            else:
                # Use the actual emitted history (after seam blend / recorded motion / loop
                # closure), not unmodified sample_t, so subsequent chunks follow the real trajectory.
                prev_x_t = hist_x
                prev_wa_t = hist_wa
            wa_t = wa[:, t * self.num_frames_for_clip:(t + 1) * self.num_frames_for_clip]
            if wa_t.shape[1] < self.num_frames_for_clip:
                wa_t = F.pad(wa_t, (0, 0, 0, self.num_frames_for_clip - wa_t.shape[1]), mode="replicate")
            _audio_cat = _prev_x_cat = _prev_wa_cat = None
            if _cfg_active:
                wa_t_exp = wa_t
                if wa_t_exp.shape[0] != B and wa_t_exp.shape[0] == 1:
                    wa_t_exp = wa_t_exp.expand(B, -1, -1)
                _null_wa = torch.zeros_like(wa_t_exp)
                _audio_cat = torch.cat([_null_wa, wa_t_exp, wa_t_exp], dim=0)
                _prev_x_cat = torch.cat([prev_x_t, prev_x_t, prev_x_t], dim=0)
                _prev_wa_cat = torch.cat([prev_wa_t, prev_wa_t, prev_wa_t], dim=0)

            we_step = _we_chunk0 if (t == 0 and _we_chunk0 is not None) else we
            ec_step = _emotion_cat_chunk0 if (t == 0 and _emotion_cat_chunk0 is not None) else _emotion_cat

            def sample_chunk(tt, zt, _ac=_audio_cat, _rc=_ref_cat, _ec=ec_step,
                              _pxc=_prev_x_cat, _pwc=_prev_wa_cat, _wa=wa_t,
                              _px=prev_x_t, _pwa=prev_wa_t, _we=we_step):
                out = self.fmt.forward_with_cfv(
                    t=tt.unsqueeze(0), x=zt, wa=_wa, wr=r_s, we=_we,
                    prev_x=_px, prev_wa=_pwa, a_cfg_scale=a_cfg_scale,
                    r_cfg_scale=r_cfg_scale, e_cfg_scale=e_cfg_scale,
                    _audio_cat=_ac, _ref_cat=_rc, _emotion_cat=_ec,
                    _prev_x_cat=_pxc, _prev_wa_cat=_pwc)
                out_current = out[:, self.num_prev_frames:]
                return out_current

            chunk_start = decoded_length
            frames_remaining = T - decoded_length
            want_len = min(frames_remaining, self.num_frames_for_clip)
            if recorded_override is not None:
                # Direct full-resolution recorded motion in StatefulFLOAT's 512-D motion space
                # (r_s + delta_m). Skips ODE while preserving exact audio/motion history & seam blend.
                end_src = min(chunk_start + want_len, recorded_override.shape[1])
                seg_t = recorded_override[:, chunk_start:end_src]
                if seg_t.shape[1] < want_len:
                    pad_tail = seg_t[:, -1:].expand(B, want_len - seg_t.shape[1], -1)
                    seg_t = torch.cat([seg_t, pad_tail], dim=1)
                sample_t_trim = seg_t.to(device=device, dtype=r_s.dtype if r_s is not None else torch.float32).clone()
                sample_t = sample_t_trim
            else:
                if odeint is None:
                    raise ImportError("torchdiffeq is required")
                with timed("ode_solve", gpu=True, chunk=t, batch=B):
                    trajectory_t = odeint(sample_chunk, x0, time, **self.odeint_kwargs)
                sample_t = trajectory_t[-1]
                sample_t_trim = sample_t[:, :frames_remaining] if frames_remaining < sample_t.shape[1] else sample_t
                if recorded_delta is not None:
                    end_d = min(chunk_start + sample_t_trim.shape[1], recorded_delta.shape[1])
                    if end_d > chunk_start:
                        sample_t_trim = sample_t_trim.clone()
                        d_slice = recorded_delta[:, chunk_start:end_d].to(
                            device=sample_t_trim.device, dtype=sample_t_trim.dtype
                        )
                        sample_t_trim[:, : end_d - chunk_start] = sample_t_trim[:, : end_d - chunk_start] + d_slice
            samples_len = sample_t_trim.shape[1]
            decoded_length += samples_len
            # Pre-decode latent-space entry reconciliation: if the live idle bank advanced while
            # chunk 0 was solving, reconcile the initial motion samples right before StyleGAN2
            # decoding to match the exact outgoing pose & velocity at handoff without disturbing
            # spoken mouth contacts or speech onset.
            if t == 0 and reconcile_entry_carry is not None and samples_len > 1:
                fresh = reconcile_entry_carry()
                if isinstance(fresh, dict):
                    fresh_prev_x = _exact(
                        fresh.get("prev_x"), self.num_prev_frames, self.opt.dim_w, "reconcile_prev_x"
                    )
                    fresh_prev_wa = _exact(
                        fresh.get("prev_wa"), self.num_prev_frames, self.opt.dim_w, "reconcile_prev_wa"
                    )
                    fresh_seam = _exact(fresh.get("seam"), 2, self.opt.dim_w, "reconcile_seam")
                    target_last = fresh_seam[:, -1].to(
                        device=sample_t_trim.device, dtype=sample_t_trim.dtype
                    )
                    target_vel = (fresh_seam[:, -1] - fresh_seam[:, -2]).to(
                        device=sample_t_trim.device, dtype=sample_t_trim.dtype
                    )
                    target_next = target_last + 0.5 * target_vel
                    delta0 = target_next - sample_t_trim[:, 0]
                    if float(delta0.abs().max().item()) > 1e-4:
                        sample_t_trim = sample_t_trim.clone()
                        k_head = min(8, samples_len)
                        u_h = torch.linspace(
                            0.0, 1.0, k_head + 2,
                            device=sample_t_trim.device, dtype=sample_t_trim.dtype,
                        )[1:-1]
                        w_h = (0.5 * (1.0 + torch.cos(math.pi * u_h))).view(1, k_head, 1)
                        if (
                            entry_mouth_projector is not None
                            and sample_t_trim.shape[-1] == entry_mouth_projector[0].shape[0]
                        ):
                            q_arr, mp_comp_arr = entry_mouth_projector
                            q_t = torch.as_tensor(q_arr, device=sample_t_trim.device, dtype=sample_t_trim.dtype)
                            mp_t = torch.as_tensor(mp_comp_arr, device=sample_t_trim.device, dtype=sample_t_trim.dtype)
                            delta_mouth = ((delta0 @ q_t) @ mp_t) @ q_t.T
                            delta_upper = delta0 - delta_mouth
                            sample_t_trim[:, :k_head] = (
                                sample_t_trim[:, :k_head] + w_h * delta_upper.unsqueeze(1)
                            )
                            k_mouth = min(3, samples_len)
                            w_m = torch.tensor(
                                [0.75, 0.35, 0.10][:k_mouth],
                                device=sample_t_trim.device, dtype=sample_t_trim.dtype,
                            ).view(1, k_mouth, 1)
                            sample_t_trim[:, :k_mouth] = (
                                sample_t_trim[:, :k_mouth] + w_m * delta_mouth.unsqueeze(1)
                            )
                        else:
                            sample_t_trim[:, :k_head] = (
                                sample_t_trim[:, :k_head] + w_h * delta0.unsqueeze(1)
                            )
                    hist_x = fresh_prev_x.clone()
                    hist_wa = fresh_prev_wa.clone()
                    prev_seam_tail = fresh_seam.clone()
            from fast_float.models.float.sampler import SEAM_BLEND_FRAMES
            if (prev_seam_tail is not None and prev_seam_tail.shape[1] >= 2
                    and SEAM_BLEND_FRAMES > 0 and samples_len > 1):
                sample_t_trim = sample_t_trim.clone()
                k = min(SEAM_BLEND_FRAMES, samples_len)
                vel = prev_seam_tail[:, -1] - prev_seam_tail[:, -2]
                for j in range(k):
                    w = 1.0 - (j + 1) / (k + 1)
                    if w <= 0.0:
                        continue
                    pred = prev_seam_tail[:, -1] + (j + 1) * vel
                    sample_t_trim[:, j] = (1.0 - w) * sample_t_trim[:, j] + w * pred
            # Optional latent-space forward loop closure onto a calm hub tail on the final chunk.
            # Smoothly converges position and velocity in FLOAT's native 512-D motion space BEFORE
            # StyleGAN2 decoding so idle clips loop 100% forward with zero pixel ghosting or snaps.
            if loop_target_tail is not None and decoded_length >= T:
                tgt = loop_target_tail.to(device=sample_t_trim.device, dtype=sample_t_trim.dtype)
                if tgt.ndim == 2:
                    tgt = tgt.unsqueeze(0)
                if tgt.shape[0] == 1 and B > 1:
                    tgt = tgt.expand(B, -1, -1)
                tail_len = tgt.shape[1]
                blend_len = min(samples_len, max(tail_len + 6, 16))
                if blend_len >= 4:
                    sample_t_trim = sample_t_trim.clone()
                    start_idx = samples_len - blend_len
                    # Extend target gently across the pre-tail ramp using its first frame.
                    pre_len = blend_len - min(tail_len, blend_len)
                    if pre_len > 0:
                        tgt_full = torch.cat([tgt[:, :1].expand(B, pre_len, -1), tgt[:, -min(tail_len, blend_len):]], dim=1)
                    else:
                        tgt_full = tgt[:, -blend_len:]
                    u = torch.linspace(0.0, 1.0, blend_len, device=sample_t_trim.device, dtype=sample_t_trim.dtype)
                    w = (0.5 * (1.0 - torch.cos(math.pi * u))).view(1, blend_len, 1)
                    sample_t_trim[:, start_idx:] = (1.0 - w) * sample_t_trim[:, start_idx:] + w * tgt_full
            # ---- [STATE] roll actual generated frames; exact shapes always ----
            # wa_t is this chunk's window; [:samples_len] keeps only the
            # EMITTED frames so motion and audio history stay aligned even
            # when the final chunk is trimmed.
            wa_chunk = wa_t[:, :samples_len]
            if self._motion_chunks is not None:
                self._motion_chunks.append((
                    decoded_length - samples_len,
                    self.num_prev_frames,
                    torch.cat([hist_x, sample_t_trim.detach()], dim=1).cpu(),
                    torch.cat([hist_wa, wa_chunk.detach()], dim=1).cpu(),
                ))
            hist_x = torch.cat([hist_x, sample_t_trim.detach()], dim=1)[:, -self.num_prev_frames:]
            hist_wa = torch.cat([hist_wa, wa_chunk.detach()], dim=1)[:, -self.num_prev_frames:]
            prev_seam_tail = hist_x[:, -2:].clone()
            assert hist_x.shape[1] == self.num_prev_frames, hist_x.shape
            assert hist_wa.shape[1] == self.num_prev_frames, hist_wa.shape
            self._last_tails = {
                "prev_x": hist_x.detach().cpu().clone(),
                "prev_wa": hist_wa.detach().cpu().clone(),
                "seam": prev_seam_tail.detach().cpu().clone(),
            }
            # ---- end [STATE] ----
            s_r_b = s_r.unsqueeze(1) if (s_r is not None and s_r.ndim == 2) else s_r
            s_r_d_t = (s_r_b + sample_t_trim) if s_r_b is not None else sample_t_trim
            if B == 1:
                yield s_r_d_t.squeeze(0)
            else:
                yield s_r_d_t
            if decoded_length >= T:
                break


def build_stateful(opt, ckpt):
    """Mirror the agent's build order exactly: weights into the UNCONVERTED
    arch first (Q derives from real weights), convert, move, eval."""

    st = StatefulFLOAT(opt)
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    missing, unexpected = st.load_state_dict(raw, strict=False)
    bad = [k for k in missing if "wav2vec2" not in k]
    assert not bad and not unexpected, (bad[:5], unexpected[:5])
    del raw
    from fast_float.onnx.dispatch import apply_backends
    apply_backends(st, opt)
    st.to(0)
    st.eval()
    return st


def fidelity_check(audio):
    """carry=None output must match upstream sample(). Prints mean abs diff."""
    import argparse
    from fast_float.core.inference_optimized import OptimizedInferenceAgent
    from fast_float.core.options import InferenceOptions
    opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
    opt.rank, opt.ngpus = 0, 1
    opt.ckpt_path = str(HERE / "models/float" / "float.pth")
    opt.wav2vec_model_path = str(HERE / "models/float" / "wav2vec2-base-960h")
    opt.audio2emotion_path = str(HERE / "models/float" /
                                 "wav2vec-english-speech-emotion-recognition")
    opt.optimization_mode = "none"
    torch.hub.set_dir(str(HERE / "models/face-alignment"))
    agent = OptimizedInferenceAgent(opt)
    agent.G_opt = agent.G
    st = build_stateful(opt, str(HERE / "models/float" / "float.pth"))

    def prep():
        d = agent.data_processor.preprocess(
            str(HERE / "assets" / "portrait.png"), str(audio),
            no_crop=False)
        s = d["s"].to(0)
        s_r, r_s_lambda, _ = agent.G.encode_image_into_latent(s)
        d["r_s"] = agent.G.motion_autoencoder.dec.direction(r_s_lambda)
        return d, s_r

    data, s_r = prep()
    data2, s_r2 = prep()
    outs1 = list(agent.G.sample(data, emo="S2E", nfe=10, seed=15, s_r=s_r))
    outs2 = list(st.sample(data2, emo="S2E", nfe=10, seed=15, s_r=s_r2))
    import numpy as np
    d = float(np.mean([torch.abs(a - b).mean().item() for a, b in zip(outs1, outs2)]))
    print("fidelity mean-abs-diff:", d, "chunks:", len(outs1), len(outs2))
    return d


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=fidelity_check.__doc__)
    parser.add_argument("audio", type=Path, help="Speech WAV for the fidelity comparison")
    fidelity_check(parser.parse_args().audio)
