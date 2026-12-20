# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Trigger logic: eye-closure timer, head-tilt rule, cooldown, blink counting, wellbeing reminders.

States: FOCUSED -> WARNING (overlay shown) -> COOLDOWN (5 s grace) -> FOCUSED
        plus PAUSED (user paused/snoozed/outside schedule), AWAY (nobody in view), CALIBRATING.
All time handling takes `now` as a parameter, so the logic is fully unit-testable.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from config import SENSITIVITY_PRESETS, Profile, Settings
from vision_engine import Metrics


class State(str, Enum):
    FOCUSED = "FOCUSED"
    WARNING = "WARNING"
    COOLDOWN = "COOLDOWN"
    PAUSED = "PAUSED"
    AWAY = "AWAY"
    CALIBRATING = "CALIBRATING"


@dataclass
class Trigger:
    kind: str                 # "eyes" | "head" | "head_face_lost"
    reason: str
    closure_duration: float
    ts: float
    metrics: Metrics


class AlertEngine:
    def __init__(self, settings: Settings, profile: Profile):
        self.s = settings
        self.profile = profile
        self.state = State.FOCUSED
        self.paused = False
        self.active_trigger: Optional[Trigger] = None
        self.eye_elapsed = 0.0
        self.blinks: deque = deque()
        self._hist: deque = deque(maxlen=15)
        self._eye_start: Optional[float] = None
        self._open_since: Optional[float] = None
        self._head_start: Optional[float] = None
        self._lost_start: Optional[float] = None
        self._cooldown_until = 0.0
        self._blink_start: Optional[float] = None

    # ---------------------------------------------------------------- thresholds
    @property
    def preset(self) -> dict:
        return SENSITIVITY_PRESETS.get(self.s.sensitivity, SENSITIVITY_PRESETS["Medium"])

    def eye_threshold(self, hour: Optional[int] = None) -> float:
        """Closure fraction above which the eyes count as 'closed' (0.50 = more than 50 %)."""
        hour = datetime.now().hour if hour is None else hour
        t = (self.s.eye_closure_threshold + self.preset["closure_delta"]
             + self.profile.learned_eye_offset + self.profile.eye_extra(hour))
        return max(0.30, min(0.90, t))

    def pitch_limit(self, hour: Optional[int] = None) -> float:
        hour = datetime.now().hour if hour is None else hour
        lim = (self.s.head_pitch_limit + self.preset["pitch_delta"]
               + self.profile.learned_pitch_offset + self.profile.pitch_extra(hour))
        return max(15.0, lim)

    # ---------------------------------------------------------------- control
    def reset_timers(self) -> None:
        self._eye_start = self._open_since = self._head_start = self._lost_start = None
        self.eye_elapsed = 0.0
        self._hist.clear()

    def set_paused(self, paused: bool) -> None:
        if paused != self.paused:
            self.paused = paused
            self.reset_timers()
            if not paused and self.state == State.PAUSED:
                self.state = State.FOCUSED

    def dismiss(self, now: float) -> None:
        """User pressed 'I'm Awake' or 'Wrong Alert': start the cooldown."""
        self.state = State.COOLDOWN
        self._cooldown_until = now + self.s.cooldown_seconds
        self.active_trigger = None
        self.reset_timers()

    def cooldown_left(self, now: float) -> float:
        return max(0.0, self._cooldown_until - now) if self.state == State.COOLDOWN else 0.0

    def blinks_per_min(self, now: float) -> int:
        while self.blinks and now - self.blinks[0] > 60.0:
            self.blinks.popleft()
        return len(self.blinks)

    # ---------------------------------------------------------------- main update
    def update(self, m: Metrics, now: float) -> Optional[Trigger]:
        if self.paused:
            self.state = State.PAUSED
            return None
        if self.state == State.WARNING:
            return None
        if self.state == State.COOLDOWN:
            if now < self._cooldown_until:
                return None
            self.state = State.FOCUSED
            self.reset_timers()
        if not m.face_found and not m.pose_found:       # nobody in front of the camera
            self.state = State.AWAY
            self.reset_timers()
            return None
        if self.state in (State.AWAY, State.PAUSED):
            self.state = State.FOCUSED

        p = self.preset
        trig: Optional[Trigger] = None

        # ---- eyes (drowsiness) ----
        if m.face_found:
            self._track_blink(m.closure, now)
            self._hist.append(m.closure)
            smoothed = float(np.median(list(self._hist)[-p["smooth"]:]))   # filters blinks/squints
            thr = self.eye_threshold()
            if smoothed >= thr:
                self._open_since = None
                if self._eye_start is None:
                    self._eye_start = now
                self.eye_elapsed = now - self._eye_start
            elif self._eye_start is not None:
                if self._open_since is None:
                    self._open_since = now
                if now - self._open_since >= p["open_debounce"]:   # eyes really are open again: reset
                    self._eye_start = self._open_since = None
                    self.eye_elapsed = 0.0
                else:
                    self.eye_elapsed = now - self._eye_start
            if self._eye_start is not None and self.eye_elapsed >= self.s.eye_closed_seconds:
                trig = Trigger("eyes", f"Eyes more than {thr * 100:.0f}% closed for {self.eye_elapsed:.0f} s",
                               self.eye_elapsed, now, m)
        else:
            self._eye_start = self._open_since = None
            self.eye_elapsed = 0.0

        # ---- head / neck ----
        if trig is None:
            limit = self.pitch_limit()
            if m.face_found and m.pitch_delta >= limit:
                self._head_start = self._head_start or now
                if now - self._head_start >= p["head_hold"]:
                    trig = Trigger("head", f"Head tilted down {m.pitch_delta:.0f}° (limit {limit:.0f}°)",
                                   0.0, now, m)
            else:
                self._head_start = None
            # Face lost while the body is still visible and the head has dropped well below the
            # shoulders: that is what a deep nod looks like to a webcam.
            if (trig is None and not m.face_found and m.pose_found and m.calibrated
                    and m.neck_rel < 0.6):
                self._lost_start = self._lost_start or now
                if now - self._lost_start >= 1.5:
                    trig = Trigger("head_face_lost", "Head dropped below shoulder line", 0.0, now, m)
            elif m.face_found:
                self._lost_start = None

        if trig:
            self.state = State.WARNING
            self.active_trigger = trig
            self.reset_timers()
        elif self.state != State.FOCUSED:
            self.state = State.FOCUSED
        return trig

    def _track_blink(self, closure: float, now: float) -> None:
        """Count blinks with hysteresis (closed > 0.6, reopened < 0.4, duration 40-600 ms)."""
        if self._blink_start is None:
            if closure > 0.6:
                self._blink_start = now
        elif closure < 0.4:
            if 0.04 <= now - self._blink_start <= 0.6:
                self.blinks.append(now)
            self._blink_start = None
        elif now - self._blink_start > 0.6:
            self._blink_start = None        # too long to be a blink


class ReminderManager:
    """Soft wellbeing nudges (tray notifications, no overlay): breaks, slouching, low blink rate."""

    def __init__(self, settings: Settings):
        self.s = settings
        self._focus_start: Optional[float] = None
        self._away_since: Optional[float] = None
        self._slouch_since: Optional[float] = None
        self._lowblink_since: Optional[float] = None
        self._last = {"slouch": 0.0, "blink": 0.0}
        self._started = None

    def update(self, m: Metrics, state: State, blinks_pm: int, now: float) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        self._started = self._started or now
        if state in (State.PAUSED, State.CALIBRATING):
            return out
        if state == State.AWAY:
            self._away_since = self._away_since or now
            if now - self._away_since >= 60:       # a real break: restart the work timer
                self._focus_start = None
            return out
        self._away_since = None
        self._focus_start = self._focus_start or now

        if self.s.break_reminders and now - self._focus_start >= self.s.break_interval_min * 60:
            self._focus_start = now
            out.append(("Time for a short break",
                        "20-20-20 rule: look at something 20 feet (6 m) away for 20 seconds, then stretch."))

        if self.s.slouch_reminders and m.pose_found and m.calibrated and m.neck_rel < 0.80:
            self._slouch_since = self._slouch_since or now
            if now - self._slouch_since >= 30 and now - self._last["slouch"] > 600:
                self._last["slouch"] = now
                out.append(("Posture check", "You've been slouching for a while. Sit tall and relax your shoulders."))
        else:
            self._slouch_since = None

        if self.s.low_blink_reminder and m.face_found and now - self._started > 120 and blinks_pm < 8:
            self._lowblink_since = self._lowblink_since or now
            if now - self._lowblink_since >= 120 and now - self._last["blink"] > 900:
                self._last["blink"] = now
                out.append(("Blink more", "Your blink rate is low, which strains the eyes. Blink slowly a few times."))
        else:
            self._lowblink_since = None
        return out
