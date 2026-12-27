#!/usr/bin/env python3
"""Standalone Google GNM v4.0 (GLR_EDGE_XXS) CPU webcam facial perception worker.

Runs inside a Python 3.12+ environment with `google-gnm[predict]` installed
(zero GPU VRAM — TensorFlow Lite XNNPACK CPU delegate) and streams compact
`GNM_JSON:{...}` perception snapshots to stdout for K.A.T.E.'s Coordinator.

Extracts:
  - 729 dense 2D facial landmarks mapped to Google GNM v4.0's semantic regions
    (upper/lower lips, left/right/middle brows, orbital regions, nose)
  - 6-DoF 3D head pose (yaw, pitch, roll in degrees) via PnP against GNM's
    3D head template mesh vertices
  - Normalized facial expression scores (smile, brow_raise, brow_furrow, mouth_open)
    with self-calibrating neutral baseline
  - Temporal gesture cues (nodding, shaking head, looking away)
"""
from __future__ import annotations

import argparse
from collections import deque
import fcntl
import json
import math
import os
import signal
import struct
import sys
import threading
import time
import warnings

# Reduce noisy C++ logging from LiteRT / TensorFlow Lite.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
warnings.filterwarnings("ignore")

import cv2
import numpy as np

try:
    from app.vision.preview_shm import PreviewFrameWriter
except ImportError:
    from preview_shm import PreviewFrameWriter

_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
_VIDIOC_S_CTRL = 0xC008561C


def _emit(payload: dict) -> None:
    sys.stdout.write("GNM_JSON:" + json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


class GNMFaceAnalyzer:
    """Maps Google GNM v4.0 729-landmark detections to 3D head pose and social cues."""

    def __init__(self) -> None:
        from gnm.prediction import gnm_loader
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import landmarks as lm_mod
        from gnm.prediction.predictors.detectors import iterative_detector
        from gnm.shape import gnm_numpy

        self.gnm_np = gnm_loader.load_gnm_from_remote(
            gnm_numpy.GNM,
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
        )
        self.det_model = lm_mod.LandmarkModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.LandmarkModelPreset.EDGE_XXS,
        )
        self.detector = iterative_detector.IterativeDetector(model=self.det_model)

        lm_vids = np.asarray(
            self.det_model.metadata.signatures[0].tasks[0].landmarks.landmark_indices,
            dtype=np.int64,
        )
        self.template_3d = np.asarray(
            self.gnm_np.template_vertex_positions[lm_vids], dtype=np.float64
        )

        def group_lm(name: str) -> np.ndarray:
            return np.where(self.gnm_np.vertex_group_mask(name)[lm_vids])[0]

        self.upper_lip = group_lm("upper_lip")
        self.lower_lip = group_lm("lower_lip")
        self.lip_all = np.union1d(self.upper_lip, self.lower_lip)
        self.left_eye = group_lm("left_orbital_region")
        self.right_eye = group_lm("right_orbital_region")
        self.left_brow = group_lm("left_brow_region")
        self.right_brow = group_lm("right_brow_region")
        self.mid_brow = group_lm("middle_brow_region")
        self.nose = group_lm("nose_region")

        # Exact mouth corners from GNM 3D lip topology extremes along head X axis.
        lip_x = self.template_3d[self.lip_all, 0]
        self.mouth_corner_a = int(self.lip_all[int(np.argmin(lip_x))])
        self.mouth_corner_b = int(self.lip_all[int(np.argmax(lip_x))])

        # Rigid face subset (nose + orbital rim) for stable 6-DoF head pose PnP.
        self.pnp_idx = np.unique(
            np.concatenate([self.nose, self.left_eye[::3], self.right_eye[::3]])
        )
        self.pnp_obj = np.ascontiguousarray(self.template_3d[self.pnp_idx], dtype=np.float64)

        # Build an orthonormal head frame directly from GNM's 3D template anatomy.
        eye_l_3d = self.template_3d[self.left_eye].mean(axis=0)
        eye_r_3d = self.template_3d[self.right_eye].mean(axis=0)
        eye_mid_3d = 0.5 * (eye_l_3d + eye_r_3d)
        lip_mid_3d = self.template_3d[self.lip_all].mean(axis=0)
        nose_mid_3d = self.template_3d[self.nose].mean(axis=0)

        # In GNM v4.0 anatomy, subject's left_eye is at +X (viewer's right) and
        # right_eye is at -X (viewer's left), +Y is up, +Z points forward out of the nose.
        e_right = eye_l_3d - eye_r_3d
        e_right /= max(float(np.linalg.norm(e_right)), 1e-8)
        e_up_raw = eye_mid_3d - lip_mid_3d
        e_up_raw /= max(float(np.linalg.norm(e_up_raw)), 1e-8)
        e_fwd = np.cross(e_right, e_up_raw)
        e_fwd /= max(float(np.linalg.norm(e_fwd)), 1e-8)
        if float(np.dot(e_fwd, nose_mid_3d - eye_mid_3d)) < 0.0:
            e_fwd = -e_fwd
        e_up = np.cross(e_fwd, e_right)
        e_up /= max(float(np.linalg.norm(e_up)), 1e-8)
        self.head_basis = np.column_stack([e_right, e_up, e_fwd])

        # Tracking & temporal smoothing state
        self._last_roi = None
        self._frames_since_detect = 0
        self._pose_history: deque[tuple[float, float, float]] = deque(maxlen=32)
        self._warmup_samples: list[tuple[float, float, float, float, float]] = []
        self._baseline: dict[str, float] | None = None
        self._smooth: dict[str, float] = {}

    def _detect_landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        h, w = rgb.shape[:2]
        need_redetect = self._last_roi is None or self._frames_since_detect >= 30
        if not need_redetect:
            try:
                lm = self.det_model.predict_from_image(rgb, roi=self._last_roi)
                pts = np.asarray(lm.image_coordinates[0], dtype=np.float32)
                sigmas = np.asarray(lm.normalized_sigmas[0], dtype=np.float32)
                med_sigma = float(np.median(sigmas))
                in_bounds = (
                    float(np.mean((pts[:, 0] >= -0.1 * w) & (pts[:, 0] <= 1.1 * w)
                                  & (pts[:, 1] >= -0.1 * h) & (pts[:, 1] <= 1.1 * h)))
                )
                if med_sigma < 0.11 and in_bounds > 0.80:
                    self._last_roi = self.det_model.roi_from_points(pts)
                    self._frames_since_detect += 1
                    return pts
            except Exception:
                pass
            self._last_roi = None

        boxes = self.detector.predict_from_image(rgb)
        if not boxes:
            self._last_roi = None
            return None
        best_box = max(boxes, key=lambda b: float(getattr(b, "confidence", 0.0)) * float(getattr(b, "area", 1.0)))
        bw = max(1.0, float(getattr(best_box, "width", 1.0)))
        bh = max(1.0, float(getattr(best_box, "height", 1.0)))
        aspect = max(bw / bh, bh / bw)
        if float(getattr(best_box, "confidence", 1.0)) < 0.45 or aspect > 2.6:
            self._last_roi = None
            return None
        roi = self.det_model.roi_from_box(best_box)
        lm = self.det_model.predict_from_image(rgb, roi=roi)
        sigmas = np.asarray(lm.normalized_sigmas[0], dtype=np.float32)
        if float(np.median(sigmas)) >= 0.115:
            self._last_roi = None
            return None
        pts = np.asarray(lm.image_coordinates[0], dtype=np.float32)
        self._last_roi = self.det_model.roi_from_points(pts)
        self._frames_since_detect = 0
        return pts

    def _estimate_pose(self, pts: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
        focal = float(max(width, height)) * 1.1
        cam_mtx = np.array(
            [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        img_pts = np.ascontiguousarray(pts[self.pnp_idx], dtype=np.float64)
        # The orbital rims are almost coplanar. Starting the iterative
        # solver from its default estimate can put them behind the camera
        # and make an attentive listener appear to turn through 80 degrees.
        try:
            ok, rvec, tvec = cv2.solvePnP(
                self.pnp_obj, img_pts, cam_mtx, None, flags=cv2.SOLVEPNP_SQPNP
            )
            if ok:
                rvec, tvec = cv2.solvePnPRefineLM(self.pnp_obj, img_pts, cam_mtx, None, rvec, tvec)
        except cv2.error:
            ok = False
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all() or tvec[2, 0] <= 0:
            return tuple(self._smooth.get(k, 0.) for k in ("yaw", "pitch", "roll"))
        rot_cam, _ = cv2.Rodrigues(rvec)
        head_in_cam = rot_cam @ self.head_basis
        fwd = head_in_cam[:, 2]
        # Face looks toward camera (-Z in OpenCV coords); flip sign if solvePnP chose opposite hemisphere.
        if fwd[2] > 0.0:
            fwd = -fwd
        yaw = math.degrees(math.atan2(float(fwd[0]), max(1e-6, float(-fwd[2]))))
        pitch = math.degrees(
            math.atan2(float(-fwd[1]), max(1e-6, math.hypot(float(fwd[0]), float(fwd[2]))))
        )
        # Compute upright roll directly from image-ordered eye centers so it stays centered around 0°.
        eye_l = pts[self.left_eye].mean(axis=0)
        eye_r = pts[self.right_eye].mean(axis=0)
        if eye_l[0] > eye_r[0]:
            eye_l, eye_r = eye_r, eye_l
        roll = math.degrees(math.atan2(float(eye_r[1] - eye_l[1]), max(1e-6, float(eye_r[0] - eye_l[0]))))
        return yaw, pitch, roll

    def _ema(self, key: str, value: float, alpha: float = 0.45) -> float:
        prev = self._smooth.get(key)
        out = value if prev is None else (alpha * value + (1.0 - alpha) * prev)
        self._smooth[key] = out
        return out

    def _detect_head_gesture(self, now: float, yaw: float, pitch: float) -> tuple[bool, bool]:
        self._pose_history.append((now, yaw, pitch))
        recent = [(t, y, p) for t, y, p in self._pose_history if now - t <= 1.25]
        if len(recent) < 5:
            return False, False
        pitches = [p for _, _, p in recent]
        yaws = [y for _, y, _ in recent]
        pitch_span = max(pitches) - min(pitches)
        yaw_span = max(yaws) - min(yaws)
        # Count sign reversals in velocity to distinguish a deliberate nod/shake from steady head turn.
        dp = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1) if abs(pitches[i + 1] - pitches[i]) > 0.8]
        dy = [yaws[i + 1] - yaws[i] for i in range(len(yaws) - 1) if abs(yaws[i + 1] - yaws[i]) > 1.0]
        p_flips = sum(1 for i in range(len(dp) - 1) if dp[i] * dp[i + 1] < 0)
        y_flips = sum(1 for i in range(len(dy) - 1) if dy[i] * dy[i + 1] < 0)
        nod = pitch_span >= 5.5 and p_flips >= 1 and yaw_span < 12.0
        shake = yaw_span >= 9.0 and y_flips >= 1 and pitch_span < 8.0
        return nod, shake

    def process(self, rgb: np.ndarray, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        t0 = time.perf_counter()
        pts = self._detect_landmarks(rgb)
        if pts is None:
            return {"present": False, "cue": "away", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

        h, w = rgb.shape[:2]
        yaw, pitch, roll = self._estimate_pose(pts, w, h)
        yaw = self._ema("yaw", yaw, 0.4)
        pitch = self._ema("pitch", pitch, 0.4)
        roll = self._ema("roll", roll, 0.4)

        # Roll-stabilize 2D landmarks around eye midpoint so head tilt never skews smile/brow ratios.
        eye_l = pts[self.left_eye].mean(axis=0)
        eye_r = pts[self.right_eye].mean(axis=0)
        if eye_l[0] > eye_r[0]:
            eye_l, eye_r = eye_r, eye_l
        eye_vec = eye_r - eye_l
        iod = max(float(np.linalg.norm(eye_vec)), 12.0)
        angle = math.atan2(float(eye_vec[1]), float(eye_vec[0]))
        ca, sa = math.cos(-angle), math.sin(-angle)
        center = 0.5 * (eye_l + eye_r)
        rel = pts - center
        rot = np.empty_like(rel)
        rot[:, 0] = rel[:, 0] * ca - rel[:, 1] * sa
        rot[:, 1] = rel[:, 0] * sa + rel[:, 1] * ca

        c_a = rot[self.mouth_corner_a]
        c_b = rot[self.mouth_corner_b]
        mouth_width = float(np.linalg.norm(c_b - c_a)) / iod
        lip_mid_y = float(rot[self.lip_all, 1].mean())
        corner_lift = (lip_mid_y - 0.5 * float(c_a[1] + c_b[1])) / iod
        mouth_open = (float(rot[self.lower_lip, 1].mean()) - float(rot[self.upper_lip, 1].mean())) / iod
        brow_y = 0.5 * (float(rot[self.left_brow, 1].mean()) + float(rot[self.right_brow, 1].mean()))
        eye_y = 0.5 * (float(rot[self.left_eye, 1].mean()) + float(rot[self.right_eye, 1].mean()))
        brow_height = (eye_y - brow_y) / iod
        brow_gap = float(
            np.linalg.norm(rot[self.right_brow].mean(axis=0) - rot[self.left_brow].mean(axis=0))
        ) / iod

        # Calibrate personal neutral baseline gently over initial frames.
        if self._baseline is None:
            self._warmup_samples.append((mouth_width, corner_lift, mouth_open, brow_height, brow_gap))
            if len(self._warmup_samples) >= 6:
                arr = np.median(np.asarray(self._warmup_samples, dtype=np.float64), axis=0)
                self._baseline = {
                    "mw": float(arr[0]),
                    "cl": float(arr[1]),
                    "mo": float(arr[2]),
                    "bh": float(arr[3]),
                    "bg": float(arr[4]),
                }
        base = self._baseline or {
            "mw": min(mouth_width, 0.66),
            "cl": min(corner_lift, 0.015),
            "mo": min(mouth_open, 0.14),
            "bh": brow_height,
            "bg": brow_gap,
        }

        # Combine relative-to-baseline delta and anatomical floor so an already-smiling face still registers.
        smile_rel = max(0.0, (mouth_width - base["mw"]) * 4.2) + max(0.0, (corner_lift - base["cl"]) * 7.5)
        smile_abs = max(0.0, (corner_lift - 0.025) * 9.0) + max(0.0, (mouth_width - 0.74) * 3.0)
        smile = self._ema("smile", float(np.clip(max(smile_rel, smile_abs), 0.0, 1.0)), 0.45)

        brow_raise = self._ema("brow_raise", float(np.clip((brow_height - base["bh"]) * 8.5, 0.0, 1.0)), 0.45)
        brow_furrow = self._ema(
            "brow_furrow",
            float(np.clip((base["bh"] - brow_height) * 7.5 + (base["bg"] - brow_gap) * 6.5, 0.0, 1.0)),
            0.45,
        )
        mouth_open_s = self._ema("mouth_open", float(np.clip((mouth_open - base["mo"]) * 5.5, 0.0, 1.0)), 0.45)

        # Slowly adapt baseline only during calm neutral posture facing forward.
        if (
            self._baseline is not None
            and abs(yaw) < 12.0
            and abs(pitch) < 12.0
            and smile < 0.25
            and brow_raise < 0.25
            and brow_furrow < 0.25
            and mouth_open_s < 0.20
        ):
            for k, val in (("mw", mouth_width), ("cl", corner_lift), ("mo", mouth_open),
                           ("bh", brow_height), ("bg", brow_gap)):
                self._baseline[k] = 0.985 * self._baseline[k] + 0.015 * val

        nod, shake = self._detect_head_gesture(now, yaw, pitch)

        if abs(yaw) >= 26.0:
            cue = "looking away"
        elif nod:
            cue = "nodding"
        elif shake:
            cue = "shaking head"
        elif smile >= 0.42:
            cue = "smiling"
        elif brow_raise >= 0.48:
            cue = "surprised"
        elif brow_furrow >= 0.48:
            cue = "concerned"
        else:
            cue = "attentive"

        return {
            "present": True,
            "cue": cue,
            "smile": round(smile, 2),
            "brow_raise": round(brow_raise, 2),
            "brow_furrow": round(brow_furrow, 2),
            "mouth_open": round(mouth_open_s, 2),
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "roll": round(roll, 1),
            "nod": nod,
            "shake": shake,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def _write_snapshot(bgr: np.ndarray, snapshot_path: str, max_width: int = 512) -> bool:
    if not snapshot_path:
        return False
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return False
    tmp = f"{snapshot_path}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(encoded.tobytes())
        os.replace(tmp, snapshot_path)
        return True
    except OSError:
        return False


def _disable_dynamic_framerate(camera_index: int) -> bool:
    """Disable UVC low-light framerate halving so 60 fps cameras stay locked at 60 fps."""
    dev = f"/dev/video{camera_index}"
    try:
        with open(dev, "rb+", buffering=0) as fh:
            fcntl.ioctl(fh, _VIDIOC_S_CTRL, bytearray(struct.pack("Ii", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)))
        return True
    except OSError:
        return False


def _open_camera(camera_index: int, preview_fps: float) -> tuple[cv2.VideoCapture | None, float]:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return None, 0.0

    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    if preview_fps > 30.0:
        # Logitech C922 and similar UVC webcams expose 60 fps at 1280x720 MJPG.
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, float(preview_fps))
        if cap.get(cv2.CAP_PROP_FPS) >= 45.0:
            _disable_dynamic_framerate(camera_index)
        else:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30.0)
    else:
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, max(15.0, float(preview_fps)))

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, float(cap.get(cv2.CAP_PROP_FPS) or 0.0)


def _prepare_preview_rgb(bgr: np.ndarray, width: int = 320, height: int = 240) -> np.ndarray:
    """Center-crop to 4:3, resize, horizontally mirror, and convert BGR->RGB for 60 fps PiP."""
    h, w = bgr.shape[:2]
    target_aspect = width / float(height)
    src_aspect = w / float(max(1, h))
    if src_aspect > target_aspect + 1e-3:
        crop_w = max(1, int(round(h * target_aspect)))
        x0 = (w - crop_w) // 2
        bgr = bgr[:, x0 : x0 + crop_w]
    elif src_aspect < target_aspect - 1e-3:
        crop_h = max(1, int(round(w / target_aspect)))
        y0 = (h - crop_h) // 2
        bgr = bgr[y0 : y0 + crop_h, :]
    small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    mirrored = cv2.flip(small, 1)
    return cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)


def _frame_fingerprint(bgr: np.ndarray) -> bytes:
    """Fast deterministic sample of a frame used to spot identical hung driver buffers."""
    return memoryview(np.ascontiguousarray(bgr[::8, ::8])).tobytes()


def run_camera_stream(
    *,
    cap,
    analyzer,
    camera_index: int = 0,
    cam_fps: float = 30.0,
    gnm_fps: float = 6.0,
    snapshot_path: str = "",
    snapshot_interval: float = 0.45,
    snapshot_max_width: int = 512,
    preview_shm: str = "",
    preview_fps: float = 60.0,
    max_frames: int = 0,
    stale_timeout: float = 2.0,
    stopping: threading.Event | None = None,
    emit=_emit,
    write_snapshot=_write_snapshot,
) -> int:
    """Run decoupled camera capture + GNM inference with strict stale-frame protection.

    A frozen or stalled camera (either `cap.read()` failing/blocking or a hung UVC driver
    repeating byte-identical frames) will NEVER re-emit `"status": "ok"` perception reports
    or rewrite `snapshot_path` with stale frames. Once no fresh frame arrives for
    `stale_timeout` seconds, the worker removes the stale snapshot and emits `"status": "stale"`.
    """
    stop_ev = stopping if stopping is not None else threading.Event()
    preview_writer: PreviewFrameWriter | None = None
    if preview_shm:
        try:
            preview_writer = PreviewFrameWriter(preview_shm, width=320, height=240)
        except OSError:
            preview_writer = None

    frame_lock = threading.Lock()
    new_frame = threading.Event()
    state: dict = {
        "bgr": None,
        "seq": 0,
        "fresh_mono": time.monotonic(),
        "fps": cam_fps,
    }

    def _capture_loop() -> None:
        min_period = (1.0 / float(preview_fps)) if preview_fps > 0 else 0.0
        window_start = time.perf_counter()
        window_frames = 0
        prev_fp: bytes | None = None
        prev_bgr: np.ndarray | None = None
        while not stop_ev.is_set():
            t_loop = time.perf_counter()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.02)
                continue
            fp = _frame_fingerprint(bgr)
            if prev_fp is not None and fp == prev_fp and prev_bgr is not None and np.array_equal(bgr, prev_bgr):
                # Identical frozen driver buffer: do not advance sequence or refresh timestamps.
                if min_period > 0.0:
                    rem = min_period - (time.perf_counter() - t_loop)
                    if rem > 0.002:
                        stop_ev.wait(rem)
                continue
            prev_fp = fp
            prev_bgr = bgr
            if preview_writer is not None:
                try:
                    preview_writer.write_rgb(_prepare_preview_rgb(bgr, preview_writer.width, preview_writer.height))
                except Exception:
                    pass
            now_m = time.monotonic()
            with frame_lock:
                state["bgr"] = bgr
                state["seq"] += 1
                state["fresh_mono"] = now_m
            new_frame.set()
            window_frames += 1
            now_p = time.perf_counter()
            if now_p - window_start >= 1.0:
                with frame_lock:
                    state["fps"] = window_frames / (now_p - window_start)
                window_start = now_p
                window_frames = 0
            # Only sleep if preview_fps is explicitly capped below camera native rate.
            if min_period > 0.0 and preview_fps < 55.0:
                rem = min_period - (time.perf_counter() - t_loop)
                if rem > 0.002:
                    stop_ev.wait(rem)

    cap_thread = threading.Thread(target=_capture_loop, name="gnm-cam-capture", daemon=True)
    cap_thread.start()

    emit({
        "status": "ready",
        "camera": camera_index,
        "camera_fps": round(cam_fps, 1),
        "model": "GNM_V4_GLR_EDGE_XXS_CPU",
    })

    period = 1.0 / max(1.0, float(gnm_fps))
    snap_interval = max(0.05, float(snapshot_interval))
    stale_limit = max(0.2, float(stale_timeout))
    wait_slice = min(0.25, max(0.05, stale_limit * 0.4))
    processed = 0
    last_processed_seq = 0
    last_snap = 0.0
    stale_reported = False
    try:
        while not stop_ev.is_set():
            loop_start = time.perf_counter()
            new_frame.wait(timeout=wait_slice)
            new_frame.clear()
            with frame_lock:
                seq = state["seq"]
                bgr = state["bgr"]
                fresh_mono = state["fresh_mono"]
                measured_fps = state["fps"]
            now_mono = time.monotonic()
            if bgr is None or seq == last_processed_seq:
                stale_age = now_mono - fresh_mono
                if stale_age >= stale_limit:
                    if snapshot_path:
                        try:
                            os.unlink(snapshot_path)
                        except FileNotFoundError:
                            pass
                        except OSError:
                            pass
                    last_snap = 0.0
                    if not stale_reported:
                        emit({
                            "status": "stale",
                            "present": False,
                            "cue": "camera stalled",
                            "has_image": False,
                            "stale_s": round(stale_age, 2),
                        })
                        stale_reported = True
                continue

            last_processed_seq = seq
            stale_reported = False
            if snapshot_path and (now_mono - last_snap >= snap_interval or processed == 0):
                if write_snapshot(bgr, snapshot_path, max_width=snapshot_max_width):
                    last_snap = now_mono
            # Downscale 720p frames to 640x360 for fast low-CPU GNM face analysis.
            gnm_bgr = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA) if bgr.shape[1] > 640 else bgr
            rgb = cv2.cvtColor(gnm_bgr, cv2.COLOR_BGR2RGB)
            snapshot = analyzer.process(rgb)
            snapshot["status"] = "ok"
            snapshot["preview_fps"] = round(float(measured_fps), 1)
            if snapshot_path:
                snapshot["has_image"] = bool(last_snap > 0.0)
            emit(snapshot)
            processed += 1
            if max_frames > 0 and processed >= max_frames:
                break
            # Back off GNM inference when nobody is present; preview thread stays at full 60 fps!
            target_period = period if snapshot.get("present") else max(period, 0.55)
            remaining = target_period - (time.perf_counter() - loop_start)
            if remaining > 0.005:
                stop_ev.wait(remaining)
    finally:
        stop_ev.set()
        cap_thread.join(timeout=1.5)
        cap.release()
        if preview_writer is not None:
            preview_writer.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Google GNM v4.0 webcam perception worker")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--image", type=str, default="", help="Analyze a single image and exit")
    parser.add_argument("--snapshot-path", type=str, default="", help="Write latest resized webcam JPEG here")
    parser.add_argument("--snapshot-interval", type=float, default=0.45, help="Minimum seconds between JPEG snapshots")
    parser.add_argument("--snapshot-width", type=int, default=384, help="Max pixel width for LLM JPEG snapshots")
    parser.add_argument("--preview-shm", type=str, default="", help="Write 60 fps mirrored RGB24 preview frames here")
    parser.add_argument("--preview-fps", type=float, default=60.0, help="Target webcam capture/preview FPS")
    parser.add_argument("--stale-timeout", type=float, default=2.0, help="Seconds without a fresh frame before marking camera stalled")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N GNM frames (0=unlimited)")
    args = parser.parse_args()

    stopping = threading.Event()

    def _handle_stop(_signum, _frame):
        stopping.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    try:
        analyzer = GNMFaceAnalyzer()
    except Exception as exc:
        _emit({"status": "error", "error": f"GNM load failed: {exc}"})
        return 1

    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            _emit({"status": "error", "error": f"Could not read image {args.image}"})
            return 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = analyzer.process(rgb)
        res["status"] = "ok"
        _emit(res)
        return 0

    cap, cam_fps = _open_camera(args.camera, args.preview_fps if args.preview_shm else min(args.preview_fps, 30.0))
    if cap is None:
        _emit({"status": "unavailable", "error": f"Camera {args.camera} unavailable"})
        return 0

    # Discard initial auto-exposure warmup frames.
    for _ in range(3):
        cap.read()

    return run_camera_stream(
        cap=cap,
        analyzer=analyzer,
        camera_index=args.camera,
        cam_fps=cam_fps,
        gnm_fps=args.fps,
        snapshot_path=args.snapshot_path,
        snapshot_interval=args.snapshot_interval,
        snapshot_max_width=args.snapshot_width,
        preview_shm=args.preview_shm,
        preview_fps=args.preview_fps,
        max_frames=args.max_frames,
        stale_timeout=args.stale_timeout,
        stopping=stopping,
    )


if __name__ == "__main__":
    raise SystemExit(main())
