# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""One-click calibration.

Collects 30-60 frames over ~2 seconds while the user sits naturally and computes:
    baseline_ear           100 % open-eye EAR (blink frames are discarded)
    baseline_head_pitch    0 degrees neutral head/neck angle
    baseline_lighting      ambient brightness
    baseline_neck_ratio    neutral neck height / shoulder width (for slouch detection)
"""
from __future__ import annotations

import dataclasses
from typing import List, Tuple

import numpy as np

from config import Profile
from vision_engine import RawFrame

PROMPT = "Sit steady, maintain your natural working posture, and look straight at the screen/camera."


class Calibrator:
    MIN_FRAMES = 30
    MAX_FRAMES = 60
    MIN_SECONDS = 2.0
    TIMEOUT = 8.0

    def __init__(self) -> None:
        self.t0 = None
        self.samples: List[RawFrame] = []
        self.done = False

    @property
    def progress(self) -> float:
        if self.t0 is None:
            return 0.0
        elapsed = (self.samples[-1].ts - self.t0) if self.samples else 0.0
        return max(0.0, min(1.0, len(self.samples) / self.MIN_FRAMES, elapsed / self.MIN_SECONDS))

    def feed(self, raw: RawFrame) -> bool:
        """Add a frame; returns True when enough data has been gathered."""
        if self.t0 is None:
            self.t0 = raw.ts
        if raw.face_found:
            self.samples.append(raw)
        elapsed = raw.ts - self.t0
        if (len(self.samples) >= self.MAX_FRAMES
                or (elapsed >= self.MIN_SECONDS and len(self.samples) >= self.MIN_FRAMES)
                or elapsed >= self.TIMEOUT):
            self.done = True
        return self.done

    def finish(self, profile: Profile) -> Tuple[bool, str, Profile]:
        if len(self.samples) < 20:
            return False, ("Calibration failed: your face was not detected clearly. Check lighting, "
                           "face the camera and try again."), profile
        ears = np.array([r.ear for r in self.samples])
        keep = ears >= np.percentile(ears, 15)           # drop blink / squint frames
        baseline_ear = float(np.median(ears[keep]))
        if not 0.12 <= baseline_ear <= 0.50:
            return False, (f"Calibration failed: eye openness looks unusual (EAR {baseline_ear:.2f}). "
                           "Open your eyes naturally, remove glare and try again."), profile
        pitch = float(np.median([r.pitch for r in self.samples]))
        light = float(np.mean([r.lighting for r in self.samples]))
        neck = [r.neck_ratio for r in self.samples if r.pose_found]
        tilt = [r.shoulder_tilt for r in self.samples if r.pose_found]
        new = dataclasses.replace(
            profile, calibrated=True, baseline_ear=baseline_ear, baseline_head_pitch=pitch,
            baseline_lighting=light,
            baseline_neck_ratio=float(np.median(neck)) if len(neck) >= 10 else profile.baseline_neck_ratio,
            baseline_shoulder_tilt=float(np.median(tilt)) if len(tilt) >= 10 else profile.baseline_shoulder_tilt,
            hourly_fp=dict(profile.hourly_fp))
        new.stamp()
        msg = f"Calibrated: eye baseline {baseline_ear:.3f}, neutral head pitch {pitch:+.1f}°, lighting {light:.0%}."
        if len(neck) < 10:
            msg += " Shoulders were not visible, so posture uses head angle only."
        if light < 0.18:
            msg += " Lighting is low; detection accuracy may suffer."
        return True, msg, new
