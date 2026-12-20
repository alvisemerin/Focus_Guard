# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Configuration, filesystem paths and persistent Settings / Profile objects.

Everything FocusGuard stores lives on the local machine:
    data/settings.json            -> app settings (this file's Settings class)
    data/focusguard_memory.db     -> SQLite adaptive memory (see adaptive_memory.py)
    data/backups/*.json           -> automatic daily JSON backups
    incidents/YYYY-MM-DD/         -> screenshots, webcam photos and incident videos
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

log = logging.getLogger("focusguard.config")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FOCUSGUARD_HOME", BASE_DIR / "data"))
DB_PATH = DATA_DIR / "focusguard_memory.db"
BACKUP_DIR = DATA_DIR / "backups"
LOG_DIR = DATA_DIR / "logs"
SETTINGS_PATH = DATA_DIR / "settings.json"
DEFAULT_INCIDENTS_DIR = BASE_DIR / "incidents"

APP_NAME = "FocusGuard"
APP_VERSION = "1.1.0"
AUTHOR = "Alvis Emerin Jobi"
COPYRIGHT_YEAR = 2026
COPYRIGHT_NOTICE = f"Copyright (c) {COPYRIGHT_YEAR} {AUTHOR}"
LICENSE_NAME = "MIT License"
SIGNATURE = f"{APP_NAME} v{APP_VERSION} | Created by {AUTHOR} | {COPYRIGHT_NOTICE} | Open source ({LICENSE_NAME})"

# Sensitivity presets. "Medium" is the default required by the spec: it strictly
# filters blinks, squints and brief glances.
#   smooth        -> frames in the median filter applied to eye closure
#   open_debounce -> seconds the eyes must stay open before the closed-timer resets
#   closure_delta -> added to the closure threshold (0.50 = "more than 50% closed")
#   pitch_delta   -> added to the head-tilt limit (degrees)
#   head_hold     -> seconds the head must stay tilted before the alert fires
SENSITIVITY_PRESETS = {
    "Low": dict(smooth=7, open_debounce=0.60, closure_delta=+0.10, pitch_delta=+5.0, head_hold=0.8),
    "Medium": dict(smooth=5, open_debounce=0.35, closure_delta=0.0, pitch_delta=0.0, head_hold=0.4),
    "High": dict(smooth=3, open_debounce=0.15, closure_delta=-0.05, pitch_delta=-5.0, head_hold=0.2),
}

# Adaptive-learning limits: deliberately conservative so the app never drifts
# into "never alerts" territory.
MAX_EYE_OFFSET = 0.15      # learned tolerance can raise the closure threshold by at most +15 points
MAX_PITCH_OFFSET = 15.0    # ...and the head-tilt limit by at most +15 degrees
EYE_STEP = 0.015           # per "Wrong Alert" (eyes)
PITCH_STEP = 1.0           # per "Wrong Alert" (head), degrees
EYE_DECAY = 0.005          # per confirmed alert: tolerance relaxes back toward the default
PITCH_DECAY = 0.25


def ensure_dirs() -> None:
    for p in (DATA_DIR, BACKUP_DIR, LOG_DIR):
        p.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    # --- camera / performance ---
    camera_index: int = 0
    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30
    infer_fps: int = 15                # AI inference rate (capture always runs at capture_fps)
    mirror_preview: bool = True
    show_mesh: bool = True
    show_pose: bool = True
    # --- detection ---
    sensitivity: str = "Medium"
    eye_closed_seconds: float = 15.0   # 10..25, spec default 15
    eye_closure_threshold: float = 0.50
    head_pitch_limit: float = 45.0
    cooldown_seconds: float = 5.0
    # --- alert ---
    alert_text: str = "WAKE UP AND CONCENTRATE ON YOUR WORK"
    overlay_opacity: int = 60          # percent, peak opacity of the pulsing red layer
    sound_enabled: bool = True
    volume: int = 80
    custom_sound: str = ""
    # --- recording ---
    buffer_seconds: int = 10
    record_mode: str = "until_dismiss"  # "until_dismiss" | "fixed"
    post_trigger_seconds: int = 10
    max_incident_seconds: int = 120
    save_screenshot: bool = True
    save_cam_photo: bool = True
    save_video: bool = True
    incidents_dir: str = str(DEFAULT_INCIDENTS_DIR)
    retention_days: int = 30           # 0 = keep forever
    # --- wellbeing add-ons ---
    break_reminders: bool = True
    break_interval_min: int = 20
    slouch_reminders: bool = True
    low_blink_reminder: bool = True
    # --- schedule / system ---
    schedule_enabled: bool = False
    schedule_start: str = "09:00"
    schedule_end: str = "18:00"
    autostart: bool = False
    start_minimized: bool = False
    minimize_to_tray: bool = True
    auto_start_monitoring: bool = False
    profile_name: str = "default"
    daily_backup_keep: int = 14

    def clamp(self) -> None:
        def c(v, lo, hi):
            return max(lo, min(hi, v))
        self.eye_closed_seconds = c(float(self.eye_closed_seconds), 10.0, 25.0)
        self.eye_closure_threshold = c(float(self.eye_closure_threshold), 0.30, 0.90)
        self.head_pitch_limit = c(float(self.head_pitch_limit), 20.0, 80.0)
        self.cooldown_seconds = c(float(self.cooldown_seconds), 1.0, 120.0)
        self.volume = int(c(int(self.volume), 0, 100))
        self.overlay_opacity = int(c(int(self.overlay_opacity), 20, 90))
        self.buffer_seconds = int(c(int(self.buffer_seconds), 3, 30))
        self.post_trigger_seconds = int(c(int(self.post_trigger_seconds), 0, 60))
        self.max_incident_seconds = int(c(int(self.max_incident_seconds), 10, 600))
        self.infer_fps = int(c(int(self.infer_fps), 5, 30))
        self.capture_fps = int(c(int(self.capture_fps), 10, 60))
        self.retention_days = int(c(int(self.retention_days), 0, 3650))
        self.break_interval_min = int(c(int(self.break_interval_min), 5, 180))
        self.daily_backup_keep = int(c(int(self.daily_backup_keep), 1, 90))
        if self.sensitivity not in SENSITIVITY_PRESETS:
            self.sensitivity = "Medium"
        if self.record_mode not in ("until_dismiss", "fixed"):
            self.record_mode = "until_dismiss"
        if not self.profile_name.strip():
            self.profile_name = "default"

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            data = json.loads(SETTINGS_PATH.read_text("utf-8"))
        except FileNotFoundError:
            return s
        except Exception:
            log.exception("Could not read settings, using defaults")
            return s
        valid = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key in valid:
                try:
                    setattr(s, key, type(getattr(s, key))(value))
                except (TypeError, ValueError):
                    pass
        s.clamp()
        return s

    def save(self) -> None:
        ensure_dirs()
        tmp = SETTINGS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), "utf-8")
        tmp.replace(SETTINGS_PATH)


@dataclass
class Profile:
    """Per-user calibration baseline + learned sensitivity offsets."""
    name: str = "default"
    calibrated: bool = False
    baseline_ear: float = 0.28          # EAR of a fully-open eye (= 100 %)
    baseline_head_pitch: float = 0.0    # neutral pitch (degrees, positive = looking down)
    baseline_lighting: float = 0.5      # mean frame brightness 0..1
    baseline_neck_ratio: float = 0.0    # (shoulder-mid y - nose y) / shoulder width
    baseline_shoulder_tilt: float = 0.0
    calibrated_at: str = ""
    learned_eye_offset: float = 0.0
    learned_pitch_offset: float = 0.0
    false_positive_count: int = 0
    confirmed_count: int = 0
    hourly_fp: dict = field(default_factory=dict)   # {"23": 4}: false alerts per hour of day

    def eye_extra(self, hour: int) -> float:
        """Extra tolerance for hours of the day that produce many false alerts."""
        return min(0.03, 0.005 * self.hourly_fp.get(str(hour), 0))

    def pitch_extra(self, hour: int) -> float:
        return min(3.0, 0.5 * self.hourly_fp.get(str(hour), 0))

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> "Profile":
        data = json.loads(text)
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def stamp(self) -> None:
        self.calibrated_at = datetime.now().isoformat(timespec="seconds")
