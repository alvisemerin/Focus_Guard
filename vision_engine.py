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
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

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


class VisionEngine:
    def __init__(self, use_pose: bool = True, refine_landmarks: bool = True):
        import mediapipe as mp  # lazy import (heavy, and absent in unit tests)
        self._mp = mp
        self.face = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=refine_landmarks,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.pose = None
        if use_pose:
            try:   # MediaPipe fetches the pose model once on first use; stay usable if that fails
                self.pose = mp.solutions.pose.Pose(
                    static_image_mode=False, model_complexity=0, smooth_landmarks=True,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            except Exception as exc:
                log.warning("Pose model unavailable (%s): shoulder/neck tracking disabled, "
                            "head-angle detection still works. Connect once to the internet and restart.", exc)
        self.contour_edges = np.array(sorted(mp.solutions.face_mesh.FACEMESH_CONTOURS), dtype=np.int32)
        self._rvec = None
        self._tvec = None
        self._ema = None  # smoothed (pitch, yaw, roll)

    def close(self) -> None:
        self.face.close()
        if self.pose:
            self.pose.close()

    # ------------------------------------------------------------------ processing
    def process(self, frame_bgr: np.ndarray, ts: Optional[float] = None) -> RawFrame:
        h, w = frame_bgr.shape[:2]
        raw = RawFrame(ts=ts or time.time(), width=w, height=h)
        raw.lighting = float(frame_bgr[::6, ::6].mean()) / 255.0
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        res = self.face.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)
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

        if self.pose is not None:
            pres = self.pose.process(rgb)
            if pres.pose_landmarks:
                arr = np.array([(p.x * w, p.y * h, p.visibility) for p in pres.pose_landmarks.landmark],
                               dtype=np.float32)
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
            if show_mesh:
                segs = pts[self.contour_edges].astype(np.int32)
                cv2.polylines(img, list(segs), False, GREEN, 1, cv2.LINE_AA)
            (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
            pad = 0.06 * (x1 - x0)
            cv2.rectangle(img, (int(x0 - pad), int(y0 - pad)), (int(x1 + pad), int(y1 + pad)), GREEN, 2)
            cv2.putText(img, "FACE", (int(x0 - pad), int(y0 - pad) - 6), FONT, 0.5, GREEN, 1, cv2.LINE_AA)
            for contour, val in ((LEFT_EYE_CONTOUR, m.open_left), (RIGHT_EYE_CONTOUR, m.open_right)):
                c = pts[contour].astype(np.int32)
                cv2.polylines(img, [c], True, GREEN, 2, cv2.LINE_AA)
                cx, cy = c.mean(axis=0).astype(int)
                cv2.putText(img, f"{val:.0f}%", (int(cx) - 18, int(cy) - 14), FONT, 0.5, GREEN, 1, cv2.LINE_AA)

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
