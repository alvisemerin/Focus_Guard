# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Computer-vision layer: eye openness (EAR), 3D head pose, neck/shoulder geometry.

Pipeline per frame:
    frame -> MediaPipe FaceMesh (478 landmarks) -> EAR per eye + solvePnP head pose
          -> MediaPipe Pose (shoulders / nose)  -> neck ratio + shoulder tilt
    RawFrame (baseline-independent numbers) -> compute_metrics(raw, profile) -> Metrics
    (Metrics are relative to the user's calibrated baseline: % eye openness, degrees of tilt.)

Head-pose sign convention: pitch is POSITIVE when the head tilts DOWN.
mediapipe is imported lazily so the pure-math helpers can be unit-tested without it.

MediaPipe compatibility: older releases (<= 0.10.21) ship the legacy `mp.solutions` API, newer ones removed it and
only offer the "Tasks" API (FaceLandmarker / PoseLandmarker, which need small .task model files). `VisionEngine`
auto-detects which one is installed and uses the matching backend, so FocusGuard works with either.
"""
from __future__ import annotations

import logging
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from config import BASE_DIR, DATA_DIR

log = logging.getLogger("focusguard.vision")

GREEN = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# FaceMesh landmark indices
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]       # p1..p6 (outer, top1, top2, inner, bot2, bot1)
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
PNP_IDX = [1, 152, 33, 263, 61, 291]               # nose tip, chin, eye outer corners, mouth corners

# Generic 3D face model in millimetres, camera-style axes: x right, y DOWN, z away from camera.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, 330.0, 65.0),       # chin
    (-225.0, -170.0, 135.0),  # landmark 33  (appears on image-left)
    (225.0, -170.0, 135.0),   # landmark 263 (appears on image-right)
    (-150.0, 150.0, 125.0),   # landmark 61  (mouth corner, image-left)
    (150.0, 150.0, 125.0),    # landmark 291 (mouth corner, image-right)
], dtype=np.float64)

# MediaPipe Pose landmark indices
P_NOSE, P_LSH, P_RSH = 0, 11, 12
POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
UPPER_BODY = [0, 7, 8, 11, 12, 13, 14, 23, 24]


@dataclass
class RawFrame:
    ts: float
    width: int
    height: int
    face_found: bool = False
    pose_found: bool = False
    ear_left: float = 0.0
    ear_right: float = 0.0
    ear: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    neck_ratio: float = 0.0
    shoulder_tilt: float = 0.0
    lighting: float = 0.0
    face_px: Optional[np.ndarray] = None   # (478, 2) pixels
    pose_px: Optional[np.ndarray] = None   # (33, 3) x, y, visibility


@dataclass
class Metrics:
    """Per-frame numbers relative to the user's calibration."""
    ts: float = 0.0
    face_found: bool = False
    pose_found: bool = False
    calibrated: bool = False
    ear: float = 0.0
    openness: float = 100.0      # % of baseline EAR, both eyes
    open_left: float = 100.0
    open_right: float = 100.0
    closure: float = 0.0         # 0 (open) .. 1 (fully closed)
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    pitch_delta: float = 0.0     # degrees below neutral (positive = head down)
    neck_ratio: float = 0.0
    neck_rel: float = 1.0        # neck ratio relative to baseline (1.0 = neutral)
    shoulder_tilt: float = 0.0
    lighting: float = 0.5
    low_light: bool = False


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def eye_aspect_ratio(pts: np.ndarray, idx: list) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)  (Soukupova & Cech, 2016)."""
    p = np.asarray(pts)[idx]
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
    return float(vertical / horizontal) if horizontal > 1e-6 else 0.0


def rotation_to_euler(R: np.ndarray) -> tuple:
    """Rotation matrix -> (pitch, yaw, roll) degrees. Pitch > 0 means head down."""
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2])))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return _wrap180(pitch), _wrap180(yaw), _wrap180(roll)


def compute_metrics(raw: RawFrame, profile) -> Metrics:
    """Convert raw measurements into calibrated percentages / degrees."""
    base = profile.baseline_ear if profile.baseline_ear > 0.05 else 0.28
    m = Metrics(ts=raw.ts, face_found=raw.face_found, pose_found=raw.pose_found,
                calibrated=profile.calibrated, lighting=raw.lighting,
                low_light=raw.lighting < 0.18)
    if raw.face_found:
        m.ear = raw.ear
        m.open_left = _clamp(raw.ear_left / base * 100.0, 0.0, 130.0)
        m.open_right = _clamp(raw.ear_right / base * 100.0, 0.0, 130.0)
        m.openness = _clamp(raw.ear / base * 100.0, 0.0, 130.0)
        m.closure = _clamp(1.0 - m.openness / 100.0, 0.0, 1.0)
        m.pitch, m.yaw, m.roll = raw.pitch, raw.yaw, raw.roll
        m.pitch_delta = raw.pitch - profile.baseline_head_pitch
    if raw.pose_found:
        m.neck_ratio = raw.neck_ratio
        m.shoulder_tilt = raw.shoulder_tilt
        if profile.baseline_neck_ratio > 0.05:
            m.neck_rel = raw.neck_ratio / profile.baseline_neck_ratio
    return m


# ====================================================================== model files (Tasks API only)
MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                            "float16/1/face_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}
MODEL_DIRS = [DATA_DIR / "models", BASE_DIR / "models"]     # put the .task files in either folder by hand if offline


class ModelUnavailable(RuntimeError):
    """A required AI model file is missing and could not be downloaded."""


def ensure_model(name: str, notify: Optional[Callable[[str], None]] = None, timeout: float = 60.0) -> Path:
    """Return the path of a MediaPipe .task model, downloading it once into data/models if needed."""
    for d in MODEL_DIRS:
        f = d / name
        if f.is_file() and f.stat().st_size > 100_000:
            return f
    dest = MODEL_DIRS[0] / name
    url = MODEL_URLS[name]
    if notify:
        notify(f"Downloading AI model {name} (one time only)...")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        if tmp.stat().st_size < 100_000:
            raise OSError("downloaded file is too small")
        tmp.replace(dest)
        return dest
    except Exception as exc:
        raise ModelUnavailable(
            f"The AI model '{name}' is missing and could not be downloaded ({exc}).\n"
            f"Connect to the internet and start FocusGuard again, or download it manually from\n  {url}\n"
            f"and save it as:\n  {dest}") from exc


# ====================================================================== MediaPipe backends
# Both backends return NORMALISED coordinates (0..1), so VisionEngine does not care which one is in use.
class _LegacyBackend:
    """mp.solutions FaceMesh + Pose (mediapipe <= 0.10.21). Models are bundled in the wheel (pose downloads once)."""
    name = "MediaPipe solutions API"

    def __init__(self, mp, use_pose: bool, refine_landmarks: bool, notify=None):
        self.face_model = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=refine_landmarks,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.pose_model = None
        if use_pose:
            try:   # MediaPipe fetches the pose model once on first use; stay usable if that fails
                self.pose_model = mp.solutions.pose.Pose(
                    static_image_mode=False, model_complexity=0, smooth_landmarks=True,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            except Exception as exc:
                log.warning("Pose model unavailable (%s): shoulder/neck tracking disabled, "
                            "head-angle detection still works. Connect once to the internet and restart.", exc)
        self.contour_edges = np.array(sorted(mp.solutions.face_mesh.FACEMESH_CONTOURS), dtype=np.int32)

    def face(self, rgb: np.ndarray, ts: float) -> Optional[np.ndarray]:
        res = self.face_model.process(rgb)
        if not res.multi_face_landmarks:
            return None
        return np.array([(p.x, p.y) for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)

    def pose(self, rgb: np.ndarray, ts: float) -> Optional[np.ndarray]:
        if self.pose_model is None:
            return None
        res = self.pose_model.process(rgb)
        if not res.pose_landmarks:
            return None
        return np.array([(p.x, p.y, p.visibility) for p in res.pose_landmarks.landmark], dtype=np.float32)

    def close(self) -> None:
        self.face_model.close()
        if self.pose_model is not None:
            self.pose_model.close()


class _TasksBackend:
    """mp.tasks FaceLandmarker + PoseLandmarker (mediapipe >= 0.10.22, where mp.solutions no longer exists)."""
    name = "MediaPipe Tasks API"

    def __init__(self, mp, use_pose: bool, refine_landmarks: bool, notify=None):
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        self._face_ms = -1
        self._pose_ms = -1
        face_path = ensure_model("face_landmarker.task", notify)          # required: raises ModelUnavailable
        self.face_model = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_path)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5, min_tracking_confidence=0.5))
        self.pose_model = None
        if use_pose:
            try:
                pose_path = ensure_model("pose_landmarker_lite.task", notify)
                self.pose_model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(pose_path)),
                    running_mode=vision.RunningMode.VIDEO, num_poses=1,
                    min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5))
            except Exception as exc:
                log.warning("Pose model unavailable (%s): shoulder/neck tracking disabled, "
                            "head-angle detection still works.", exc)
        self.contour_edges = self._load_contours(vision)

    @staticmethod
    def _load_contours(vision) -> np.ndarray:
        try:
            conns = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
            return np.array([(c.start, c.end) for c in conns], dtype=np.int32)
        except Exception:
            log.warning("Face contour table not available in this MediaPipe version: drawing eyes only")
            return np.zeros((0, 2), dtype=np.int32)

    def _image(self, rgb: np.ndarray):
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    @staticmethod
    def _next_ms(ts: float, last: int) -> int:
        """VIDEO mode needs strictly increasing millisecond timestamps (per landmarker)."""
        return max(int(ts * 1000.0), last + 1)

    def face(self, rgb: np.ndarray, ts: float) -> Optional[np.ndarray]:
        self._face_ms = self._next_ms(ts, self._face_ms)
        res = self.face_model.detect_for_video(self._image(rgb), self._face_ms)
        if not res.face_landmarks:
            return None
        return np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float32)

    def pose(self, rgb: np.ndarray, ts: float) -> Optional[np.ndarray]:
        if self.pose_model is None:
            return None
        self._pose_ms = self._next_ms(ts, self._pose_ms)
        res = self.pose_model.detect_for_video(self._image(rgb), self._pose_ms)
        if not res.pose_landmarks:
            return None
        return np.array([(p.x, p.y, p.visibility if p.visibility is not None else 0.0)
                         for p in res.pose_landmarks[0]], dtype=np.float32)

    def close(self) -> None:
        self.face_model.close()
        if self.pose_model is not None:
            self.pose_model.close()


def create_backend(use_pose: bool = True, refine_landmarks: bool = True, notify=None):
    """Pick the backend that matches the installed MediaPipe."""
    import mediapipe as mp  # lazy import (heavy, and absent in unit tests)
    solutions = getattr(mp, "solutions", None)
    if solutions is not None and hasattr(solutions, "face_mesh"):
        return _LegacyBackend(mp, use_pose, refine_landmarks, notify)
    if hasattr(mp, "tasks"):
        return _TasksBackend(mp, use_pose, refine_landmarks, notify)
    raise RuntimeError(f"This MediaPipe version ({getattr(mp, '__version__', '?')}) has neither the solutions "
                       "nor the tasks API. Reinstall with:  pip install \"mediapipe==0.10.21\" \"numpy<2\"")


class VisionEngine:
    def __init__(self, use_pose: bool = True, refine_landmarks: bool = True, notify=None, backend=None):
        self.backend = backend or create_backend(use_pose, refine_landmarks, notify)
        log.info("Vision backend: %s", self.backend.name)
        self.contour_edges = self.backend.contour_edges
        self._rvec = None
        self._tvec = None
        self._ema = None  # smoothed (pitch, yaw, roll)

    @property
    def has_pose(self) -> bool:
        return getattr(self.backend, "pose_model", True) is not None

    def close(self) -> None:
        self.backend.close()

    # ------------------------------------------------------------------ processing
    def process(self, frame_bgr: np.ndarray, ts: Optional[float] = None) -> RawFrame:
        h, w = frame_bgr.shape[:2]
        ts = ts or time.time()
        raw = RawFrame(ts=ts, width=w, height=h)
        raw.lighting = float(frame_bgr[::6, ::6].mean()) / 255.0
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        face = self.backend.face(rgb, ts)
        if face is not None:
            pts = face * np.array([w, h], dtype=np.float32)
            raw.face_found, raw.face_px = True, pts
            raw.ear_left = eye_aspect_ratio(pts, LEFT_EYE_EAR)
            raw.ear_right = eye_aspect_ratio(pts, RIGHT_EYE_EAR)
            raw.ear = (raw.ear_left + raw.ear_right) / 2.0
            ang = self._head_pose(pts, w, h)
            if ang is not None:
                raw.pitch, raw.yaw, raw.roll = ang
            elif self._ema is not None:
                raw.pitch, raw.yaw, raw.roll = self._ema
        else:
            self._rvec = self._tvec = None

        pose = self.backend.pose(rgb, ts)
        if pose is not None:
            arr = pose * np.array([w, h, 1.0], dtype=np.float32)
            raw.pose_px = arr
            nose, ls, rs = arr[P_NOSE], arr[P_LSH], arr[P_RSH]
            if nose[2] > 0.3 and ls[2] > 0.5 and rs[2] > 0.5:
                width = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
                if width > 1.0:
                    raw.pose_found = True
                    raw.neck_ratio = float(((ls[1] + rs[1]) / 2.0 - nose[1]) / width)
                    a, b = sorted((ls, rs), key=lambda p: p[0])
                    raw.shoulder_tilt = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        return raw

    def _head_pose(self, pts: np.ndarray, w: int, h: int):
        img = pts[PNP_IDX].astype(np.float64)
        cam = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1))
        try:
            if self._rvec is None:
                ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, img, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            else:
                ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, img, cam, dist, rvec=self._rvec.copy(),
                                              tvec=self._tvec.copy(), useExtrinsicGuess=True,
                                              flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            self._rvec = self._tvec = None
            return None
        if not ok or tvec[2, 0] <= 0:       # face behind the camera = flipped/invalid solution
            self._rvec = self._tvec = None
            return None
        self._rvec, self._tvec = rvec, tvec
        R, _ = cv2.Rodrigues(rvec)
        angles = rotation_to_euler(R)
        if self._ema is None:
            self._ema = angles
        else:                                # light smoothing against landmark jitter
            self._ema = tuple(0.55 * a + 0.45 * e for a, e in zip(angles, self._ema))
        return self._ema

    # ------------------------------------------------------------------ drawing
    def draw(self, frame: np.ndarray, raw: RawFrame, m: Metrics, mirror: bool = True,
             show_mesh: bool = True, show_pose: bool = True) -> np.ndarray:
        """Return a preview image with green face box/mesh, eye contours (+ openness %) and skeleton."""
        img = cv2.flip(frame, 1) if mirror else frame.copy()
        w = img.shape[1]

        def T(a):  # mirror x coordinates when the preview is flipped
            a = np.array(a, dtype=np.float32)
            if mirror:
                a[..., 0] = (w - 1) - a[..., 0]
            return a

        if raw.face_found and raw.face_px is not None:
            pts = T(raw.face_px)
            if show_mesh and len(self.contour_edges):
                segs = pts[self.contour_edges].astype(np.int32)
                cv2.polylines(img, list(segs), False, GREEN, 1, cv2.LINE_AA)
            (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
            pad = 0.06 * (x1 - x0)
            cv2.rectangle(img, (int(x0 - pad), int(y0 - pad)), (int(x1 + pad), int(y1 + pad)), GREEN, 2)
            cv2.putText(img, "FACE", (int(x0 - pad), int(y0 - pad) - 6), FONT, 0.5, GREEN, 1, cv2.LINE_AA)
            face_cx = (x0 + x1) / 2.0
            for contour, val in ((LEFT_EYE_CONTOUR, m.open_left), (RIGHT_EYE_CONTOUR, m.open_right)):
                c = pts[contour].astype(np.int32)
                cv2.polylines(img, [c], True, GREEN, 2, cv2.LINE_AA)
                cx, cy = c.mean(axis=0).astype(int)
                label = f"{val:.0f}%"
                (tw, _), _ = cv2.getTextSize(label, FONT, 0.5, 1)
                # put each label on the OUTER side of its eye so the two never overlap on small faces
                tx = int(c[:, 0].min()) - tw - 6 if cx < face_cx else int(c[:, 0].max()) + 6
                cv2.putText(img, label, (tx, int(cy) - 8), FONT, 0.5, GREEN, 1, cv2.LINE_AA)

        if show_pose and raw.pose_px is not None:
            xy, vis = T(raw.pose_px[:, :2]), raw.pose_px[:, 2]
            for a, b in POSE_LINES:
                if vis[a] > 0.5 and vis[b] > 0.5:
                    cv2.line(img, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), GREEN, 2, cv2.LINE_AA)
            if raw.pose_found:   # neck line: nose -> shoulder midpoint
                mid = (xy[P_LSH] + xy[P_RSH]) / 2.0
                cv2.line(img, tuple(xy[P_NOSE].astype(int)), tuple(mid.astype(int)), GREEN, 2, cv2.LINE_AA)
            vis_pts = [xy[i] for i in UPPER_BODY if vis[i] > 0.5]
            if len(vis_pts) >= 3:
                arr = np.array(vis_pts)
                (x0, y0), (x1, y1) = arr.min(0), arr.max(0)
                cv2.rectangle(img, (int(x0 - 12), int(y0 - 12)), (int(x1 + 12), int(y1 + 12)), GREEN, 1)
                cv2.putText(img, "UPPER BODY", (int(x0 - 12), int(y1 + 28)), FONT, 0.45, GREEN, 1, cv2.LINE_AA)
            for i in UPPER_BODY:
                if vis[i] > 0.5:
                    cv2.circle(img, tuple(xy[i].astype(int)), 4, GREEN, -1, cv2.LINE_AA)
        return img
