# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Threads and the controller that wires everything together.

Thread 1  CaptureThread      reads the webcam, feeds the RAM ring buffer and the live incident feed
Thread 2  InferenceWorker    FaceMesh / Pose / alert logic, emits Qt signals to the UI
Thread 3  Qt main thread     dashboard, tray, full-screen overlay (MonitorController lives here)
Thread 4  IncidentRecorder   asynchronous disk writes (see recorder.py)
"""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from datetime import datetime, time as dtime
from typing import Optional

import cv2
from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtGui import QImage

from adaptive_memory import AdaptiveMemory, apply_learning
from alert_engine import AlertEngine, ReminderManager, State
from audio import AlertSound
from calibration import Calibrator
from config import Profile, Settings
from recorder import FrameRing, IncidentRecorder, grab_screen
from ui_overlay import OverlayManager
from vision_engine import VisionEngine, compute_metrics

log = logging.getLogger("focusguard.workers")


class CaptureThread(threading.Thread):
    def __init__(self, settings: Settings, ring: FrameRing, recorder: IncidentRecorder):
        super().__init__(daemon=True, name="CaptureThread")
        self.s, self.ring, self.recorder = settings, ring, recorder
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self.connected = False
        self.error = ""
        self.fps = 0.0

    def stop(self) -> None:
        self._halt.set()

    def get_latest(self, last_seq: int):
        with self._lock:
            return self._latest if self._latest and self._latest[0] > last_seq else None

    def _open(self):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.s.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.s.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.s.capture_height)
        cap.set(cv2.CAP_PROP_FPS, self.s.capture_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self) -> None:
        cap, fails, last, fps = None, 0, time.time(), 30.0
        while not self._halt.is_set():
            if cap is None:                                  # (re)connect, e.g. after unplugging
                cap = self._open()
                if cap is None:
                    self.connected = False
                    self.error = f"Cannot open camera {self.s.camera_index}"
                    self._halt.wait(2.0)
                    continue
                self.connected, self.error = True, ""
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 30:
                    cap.release()
                    cap, self.connected, self.error = None, False, "Camera disconnected, retrying..."
                    fails = 0
                time.sleep(0.01)
                continue
            fails = 0
            ts = time.time()
            with self._lock:
                self._seq += 1
                self._latest = (self._seq, ts, frame)
            self.ring.push(ts, frame)                        # pre-event rolling buffer
            self.recorder.feed(frame, ts)                    # live incident video (when active)
            if ts > last:
                fps = 0.9 * fps + 0.1 / (ts - last)
                self.fps = fps
            last = ts
        if cap is not None:
            cap.release()
        self.connected = False


def _qimage(bgr) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def _parse_hhmm(text: str) -> dtime:
    try:
        h, m = text.split(":")
        return dtime(int(h), int(m))
    except Exception:
        return dtime(0, 0)


class InferenceWorker(QThread):
    frame_ready = Signal(QImage, object)
    alert_triggered = Signal(object)
    notification = Signal(str, str)
    calibration_progress = Signal(float)
    calibration_finished = Signal(bool, str)
    profile_updated = Signal(object)
    info_message = Signal(str)
    fatal = Signal(str)

    def __init__(self, settings: Settings, profile: Profile, memory: AdaptiveMemory,
                 capture: CaptureThread, ring: FrameRing, recorder: IncidentRecorder):
        super().__init__()
        self.s, self.profile, self.memory = settings, profile, memory
        self.capture, self.ring, self.recorder = capture, ring, recorder
        self._cmds: queue.SimpleQueue = queue.SimpleQueue()
        self._paused = False
        self._snooze_until = 0.0
        self._cal: Optional[Calibrator] = None
        self._last_seq = 0
        self._next_t = 0.0

    def send(self, *cmd) -> None:
        self._cmds.put(cmd)

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        sid = None
        try:
            self._engine = VisionEngine(use_pose=True, notify=self.info_message.emit)
            try:
                import mss
                self._sct = mss.mss()                     # created in THIS thread (mss is thread-bound)
            except Exception:
                log.warning("mss unavailable: screenshots disabled")
                self._sct = None
            self._alert = AlertEngine(self.s, self.profile)
            self._reminders = ReminderManager(self.s)
            sid = self.memory.start_session(self.profile.name)
            self._stats = dict(monitored=0.0, focused=0.0, warnings=0)
            self._loop(sid)
        except Exception as exc:
            log.exception("Inference worker crashed")
            self.fatal.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if sid is not None:
                self._flush_session(sid)
            try:
                self._engine.close()
            except Exception:
                pass

    def _flush_session(self, sid: int) -> None:
        st = self._stats
        self.memory.update_session(sid, st["monitored"], st["focused"], st["warnings"], len(self._alert.blinks))

    def _in_schedule(self) -> bool:
        if not self.s.schedule_enabled:
            return True
        now, a, b = datetime.now().time(), _parse_hhmm(self.s.schedule_start), _parse_hhmm(self.s.schedule_end)
        return (a <= now <= b) if a <= b else (now >= a or now <= b)      # supports overnight ranges

    def _loop(self, sid: int) -> None:
        last_ts, last_flush, fps_i = None, time.time(), 15.0
        while not self.isInterruptionRequested():
            self._drain_commands()
            item = self.capture.get_latest(self._last_seq)
            if item is None:
                self.msleep(4)
                continue
            seq, ts, frame = item
            self._last_seq = seq
            if ts < self._next_t:
                continue                                    # throttle AI to infer_fps
            self._next_t = ts + 1.0 / max(5, self.s.infer_fps)
            t_start = time.time()
            raw = self._engine.process(frame, ts)
            dt = min(1.0, ts - last_ts) if last_ts else 0.0
            last_ts = ts

            if self._cal is not None:                       # ---- calibration mode ----
                done = self._cal.feed(raw)
                self.calibration_progress.emit(self._cal.progress)
                m = compute_metrics(raw, self.profile)
                if done:
                    ok, msg, new = self._cal.finish(self.profile)
                    self._cal = None
                    if ok:
                        self.profile.__dict__.update(new.__dict__)
                        self.memory.save_profile(self.profile)
                        self.memory.log_calibration(self.profile)
                        self.profile_updated.emit(Profile(**{**self.profile.__dict__}))
                    self.calibration_finished.emit(ok, msg)
                self._emit(frame, raw, m, "CALIBRATING", fps_i)
                continue

            m = compute_metrics(raw, self.profile)
            snoozed = ts < self._snooze_until
            self._alert.set_paused(self._paused or snoozed or not self._in_schedule())
            trig = self._alert.update(m, ts)
            state = self._alert.state

            if state in (State.FOCUSED, State.COOLDOWN, State.WARNING, State.AWAY):
                self._stats["monitored"] += dt
                if state == State.FOCUSED:
                    self._stats["focused"] += dt
            for title, text in self._reminders.update(m, state, self._alert.blinks_per_min(ts), ts):
                self.notification.emit(title, text)
            if trig is not None:
                self._fire(trig, frame, m)
            self._emit(frame, raw, m, self._alert.state.value, fps_i)

            proc = time.time() - t_start
            if proc > 0:
                fps_i = 0.9 * fps_i + 0.1 * min(1.0 / proc, float(self.s.infer_fps))
            if time.time() - last_flush > 30:
                self._flush_session(sid)
                last_flush = time.time()

    # ------------------------------------------------------------------ helpers
    def _emit(self, frame, raw, m, status: str, fps_i: float) -> None:
        img = self._engine.draw(frame, raw, m, self.s.mirror_preview, self.s.show_mesh, self.s.show_pose)
        now = raw.ts
        telemetry = dict(
            status=status, openness=m.openness, closure=m.closure, ear=m.ear, pitch=m.pitch, yaw=m.yaw,
            roll=m.roll, pitch_delta=m.pitch_delta, neck_rel=m.neck_rel, face=m.face_found, pose=m.pose_found,
            eye_timer=self._alert.eye_elapsed, eye_limit=self.s.eye_closed_seconds,
            pitch_limit=self._alert.pitch_limit(), blinks_pm=self._alert.blinks_per_min(now),
            cooldown_left=self._alert.cooldown_left(now), lighting=m.lighting, low_light=m.low_light,
            calibrated=m.calibrated, fps_capture=self.capture.fps, fps_infer=fps_i,
            camera_ok=self.capture.connected)
        self.frame_ready.emit(_qimage(img), telemetry)

    def _fire(self, trig, frame, m) -> None:
        """Order matters: screenshot FIRST (before the red overlay appears), then record, then alert the UI."""
        screen = grab_screen(self._sct) if (self.s.save_screenshot and self._sct) else None
        info = dict(ear_value=m.ear, openness=m.openness, closure_duration=trig.closure_duration,
                    head_pitch=m.pitch, pitch_delta=m.pitch_delta, ambient_light=m.lighting)
        paths = self.recorder.begin(trig.kind, trig.reason, info, self.ring.snapshot(), screen, frame.copy())
        event_id = self.memory.log_event(self.profile.name, trig.kind, trig.reason, info, paths["dir"])
        self._stats["warnings"] += 1
        self.alert_triggered.emit(dict(event_id=event_id, kind=trig.kind, reason=trig.reason, test=False))

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            name = cmd[0]
            if name == "calibrate":
                self._cal = Calibrator()
                self._alert.reset_timers()
            elif name == "pause":
                self._paused = bool(cmd[1])
                self._snooze_until = 0.0
            elif name == "snooze":
                self._snooze_until = time.time() + cmd[1]
            elif name == "profile":
                self.profile = cmd[1]
                self._alert.profile = cmd[1]
            elif name == "dismiss":
                self._on_dismiss(bool(cmd[1]), cmd[2])

    def _on_dismiss(self, false_positive: bool, event_id: Optional[int]) -> None:
        trig = self._alert.active_trigger
        self._alert.dismiss(time.time())
        self.recorder.on_dismiss()
        if event_id:
            self.memory.set_feedback(event_id, "false_positive" if false_positive else "confirmed")
        if trig is not None:
            msg = apply_learning(self.profile, trig.kind, false_positive, datetime.now().hour)
            self.memory.save_profile(self.profile)
            self.profile_updated.emit(Profile(**{**self.profile.__dict__}))
            self.info_message.emit(msg)


class MonitorController(QObject):
    """Owns the worker threads, overlay and audio; the UI only talks to this object."""
    frame_ready = Signal(QImage, object)
    notification = Signal(str, str)
    calibration_progress = Signal(float)
    calibration_finished = Signal(bool, str)
    profile_updated = Signal(object)
    info_message = Signal(str)
    monitoring_changed = Signal(bool)
    alert_shown = Signal(bool)
    camera_status = Signal(bool, str)
    error = Signal(str)

    def __init__(self, settings: Settings, memory: AdaptiveMemory, profile: Profile):
        super().__init__()
        self.s, self.memory, self.profile = settings, memory, profile
        self.ring = FrameRing(settings.buffer_seconds, settings.capture_fps)
        self.recorder = IncidentRecorder(settings)
        self.recorder.start()
        self.audio = AlertSound(settings)
        self.overlay = OverlayManager()
        self.overlay.resume.connect(lambda: self._dismiss(False))
        self.overlay.false_positive.connect(lambda: self._dismiss(True))
        self.capture: Optional[CaptureThread] = None
        self.worker: Optional[InferenceWorker] = None
        self._alert_info: Optional[dict] = None
        self._cam_timer = QTimer(self, interval=1000, timeout=self._check_camera)

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def start(self) -> None:
        if self.running:
            return
        self.ring.resize(self.s.buffer_seconds, self.s.capture_fps)
        self.capture = CaptureThread(self.s, self.ring, self.recorder)
        self.capture.start()
        w = InferenceWorker(self.s, self.profile, self.memory, self.capture, self.ring, self.recorder)
        w.frame_ready.connect(self.frame_ready)
        w.notification.connect(self.notification)
        w.calibration_progress.connect(self.calibration_progress)
        w.calibration_finished.connect(self.calibration_finished)
        w.profile_updated.connect(self._on_profile)
        w.info_message.connect(self.info_message)
        w.alert_triggered.connect(self._on_alert)
        w.fatal.connect(self._on_fatal)
        self.worker = w
        w.start()
        self._cam_timer.start()
        self.monitoring_changed.emit(True)

    def stop(self) -> None:
        self._cam_timer.stop()
        self._close_alert()
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait(5000)
            self.worker = None
        if self.capture is not None:
            self.capture.stop()
            self.capture.join(2.0)
            self.capture = None
        self.recorder.end()
        self.monitoring_changed.emit(False)

    def shutdown(self) -> None:
        self.stop()
        self.recorder.shutdown()

    # ---- commands from the UI
    def calibrate(self) -> None:
        if not self.running:
            self.start()
        self.worker.send("calibrate")

    def pause(self, paused: bool) -> None:
        if self.worker:
            self.worker.send("pause", paused)

    def snooze(self, minutes: int) -> None:
        if self.worker:
            self.worker.send("snooze", minutes * 60)

    def set_profile(self, profile: Profile) -> None:
        self.profile = profile
        if self.worker:
            self.worker.send("profile", profile)

    def reset_learning(self) -> None:
        self.set_profile(self.memory.reset_learning(self.profile))
        self.profile_updated.emit(self.profile)

    def test_alert(self) -> None:
        self._on_alert(dict(event_id=None, kind="test", test=True,
                            reason="This is a test alert. Nothing is recorded."))

    # ---- internals
    def _on_profile(self, p: Profile) -> None:
        # The worker owns the live profile; keep a copy for the UI.
        self.profile = self.worker.profile if self.worker else p
        self.profile_updated.emit(p)

    def _on_alert(self, info: dict) -> None:
        self._alert_info = info
        self.audio.play()
        self.overlay.show_alert(self.s.alert_text, info.get("reason", ""), self.s.overlay_opacity)
        self.alert_shown.emit(True)

    def _close_alert(self) -> None:
        self.audio.stop()
        self.overlay.hide_alert()
        self._alert_info = None

    def _dismiss(self, false_positive: bool) -> None:
        info = self._alert_info
        self._close_alert()
        self.alert_shown.emit(False)
        if info and not info.get("test") and self.worker:
            self.worker.send("dismiss", false_positive, info.get("event_id"))

    def _on_fatal(self, msg: str) -> None:
        self.error.emit(msg)
        QTimer.singleShot(0, self.stop)

    def _check_camera(self) -> None:
        if self.capture:
            self.camera_status.emit(self.capture.connected, self.capture.error)
