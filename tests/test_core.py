# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Core-logic tests (no webcam, no Qt, no mediapipe needed):  pytest -q"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adaptive_memory import AdaptiveMemory, apply_learning
from alert_engine import AlertEngine, State
from config import Profile, Settings
from recorder import FrameRing
from system_utils import cleanup_old_incidents
from vision_engine import (LEFT_EYE_EAR, Metrics, RawFrame, compute_metrics, eye_aspect_ratio,
                           rotation_to_euler)


def metrics(closure=0.0, pitch_delta=0.0, face=True):
    return Metrics(face_found=face, closure=closure, openness=(1 - closure) * 100, pitch_delta=pitch_delta,
                   calibrated=True)


def run(engine, seq, step=0.1, t0=1000.0):
    """seq: list of Metrics; returns (trigger, time) of first trigger."""
    t = t0
    for m in seq:
        trig = engine.update(m, t)
        if trig:
            return trig, t - t0
        t += step
    return None, t - t0


def make_engine(**kw):
    s = Settings(**kw)
    return AlertEngine(s, Profile())


def test_ear_open_vs_closed():
    pts = np.zeros((478, 2))
    # open eye: width 30, height 12 -> EAR = (12+12)/(2*30) = 0.4
    for i, (x, y) in zip(LEFT_EYE_EAR, [(0, 0), (10, -6), (20, -6), (30, 0), (20, 6), (10, 6)]):
        pts[i] = (x, y)
    assert abs(eye_aspect_ratio(pts, LEFT_EYE_EAR) - 0.4) < 1e-6
    for i, (x, y) in zip(LEFT_EYE_EAR, [(0, 0), (10, -0.5), (20, -0.5), (30, 0), (20, 0.5), (10, 0.5)]):
        pts[i] = (x, y)
    assert eye_aspect_ratio(pts, LEFT_EYE_EAR) < 0.05


def test_euler_pitch_positive_when_looking_down():
    th = np.radians(30)
    R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    pitch, yaw, roll = rotation_to_euler(R)
    assert abs(pitch - 30) < 1e-6 and abs(yaw) < 1e-6 and abs(roll) < 1e-6


def test_compute_metrics_percent_of_baseline():
    p = Profile(calibrated=True, baseline_ear=0.30, baseline_head_pitch=5.0)
    raw = RawFrame(ts=1, width=640, height=480, face_found=True, ear=0.15, ear_left=0.15, ear_right=0.15, pitch=52.0)
    m = compute_metrics(raw, p)
    assert abs(m.openness - 50) < 1e-6 and abs(m.closure - 0.5) < 1e-6 and abs(m.pitch_delta - 47) < 1e-6


def test_eyes_closed_15s_triggers_not_before():
    e = make_engine()
    trig, t = run(e, [metrics(closure=0.8)] * 200)
    assert trig and trig.kind == "eyes" and 14.9 <= t <= 15.3
    assert e.state == State.WARNING


def test_blinks_and_brief_closures_never_trigger():
    e = make_engine()
    seq = []
    for _ in range(40):                       # 40 blinks of 0.2 s, 2 s apart
        seq += [metrics(0.9)] * 2 + [metrics(0.0)] * 18
    assert run(e, seq)[0] is None
    seq = ([metrics(0.9)] * 100 + [metrics(0.0)] * 10) * 3     # 10 s closed, opens 1 s, repeat: resets each time
    assert run(make_engine(), seq)[0] is None


def test_open_eyes_reset_timer():
    e = make_engine()
    seq = [metrics(0.8)] * 120 + [metrics(0.0)] * 10 + [metrics(0.8)] * 120
    assert run(e, seq)[0] is None          # 12 s + 12 s with a real reopen in between


def test_configurable_threshold_slider():
    e = make_engine(eye_closed_seconds=10)
    trig, t = run(e, [metrics(0.8)] * 200)
    assert trig and 9.9 <= t <= 10.3


def test_head_tilt_45_triggers_and_44_does_not():
    assert run(make_engine(), [metrics(pitch_delta=44)] * 100)[0] is None
    trig, t = run(make_engine(), [metrics(pitch_delta=47)] * 100)
    assert trig and trig.kind == "head" and t < 1.0


def test_cooldown_5_seconds_then_rearm():
    e = make_engine()
    trig, _ = run(e, [metrics(pitch_delta=60)] * 50, t0=0)
    assert trig
    e.dismiss(10.0)
    assert e.state == State.COOLDOWN
    assert e.update(metrics(pitch_delta=60), 12.0) is None       # still cooling down
    assert e.update(metrics(pitch_delta=60), 15.1) is None       # cooldown over; head-hold timer starts
    assert e.update(metrics(pitch_delta=60), 15.6) is not None   # fires again


def test_away_when_no_face_and_no_pose():
    e = make_engine()
    e.update(Metrics(face_found=False, pose_found=False), 1.0)
    assert e.state == State.AWAY


def test_face_lost_head_drop_triggers():
    e = make_engine()
    m = Metrics(face_found=False, pose_found=True, calibrated=True, neck_rel=0.3)
    trig, t = run(e, [m] * 40)
    assert trig and trig.kind == "head_face_lost" and 1.4 <= t <= 1.8


def test_learning_is_conservative_and_capped():
    p = Profile()
    for _ in range(100):
        apply_learning(p, "eyes", True, 23)
        apply_learning(p, "head", True, 23)
    assert p.learned_eye_offset <= 0.15 and p.learned_pitch_offset <= 15.0
    assert p.eye_extra(23) <= 0.03 and p.pitch_extra(23) <= 3.0
    before = p.learned_eye_offset
    apply_learning(p, "eyes", False, 23)
    assert p.learned_eye_offset < before                          # confirmed alerts relax tolerance


def test_wrong_alert_raises_effective_threshold():
    e = make_engine()
    base = e.eye_threshold(hour=10)
    apply_learning(e.profile, "eyes", True, 10)
    assert e.eye_threshold(hour=10) > base


def test_memory_roundtrip_backup_restore(tmp_path):
    mem = AdaptiveMemory(tmp_path / "m.db", tmp_path / "bk")
    p = mem.load_profile("alice")
    p.baseline_ear = 0.31
    p.calibrated = True
    mem.save_profile(p)
    assert mem.load_profile("alice").baseline_ear == 0.31
    eid = mem.log_event("alice", "eyes", "test", dict(ear_value=0.1, closure_duration=15, head_pitch=3,
                                                       ambient_light=0.4), str(tmp_path))
    mem.set_feedback(eid, "false_positive")
    ev = mem.recent_events("alice")[0]
    assert ev["feedback"] == "false_positive" and ev["closure_duration"] == 15
    assert mem.daily_summary("alice", 3)[-1]["false_positive"] == 1
    path = mem.backup_daily(force=True)
    assert json.loads(path.read_text())["events"]
    mem2 = AdaptiveMemory(tmp_path / "m2.db", tmp_path / "bk2")
    assert mem2.restore_from_backup(path) >= 2
    assert mem2.load_profile("alice").baseline_ear == 0.31
    p = mem.reset_learning(mem.load_profile("alice"))
    assert p.learned_eye_offset == 0 and p.baseline_ear == 0.31   # calibration survives the reset


def test_ring_buffer_keeps_only_last_seconds():
    ring = FrameRing(seconds=10, fps=30)
    frame = np.zeros((48, 64, 3), np.uint8)
    for i in range(30 * 25):
        ring.push(1000 + i / 30, frame)
    snap = ring.snapshot()
    assert 10 * 30 - 2 <= len(snap) <= 10 * 30 + 2
    assert snap[-1][0] - snap[0][0] <= 10.0


def test_cleanup_only_removes_dated_old_folders(tmp_path):
    (tmp_path / "2000-01-01").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "2999-01-01").mkdir()
    assert cleanup_old_incidents(str(tmp_path), 30) == 1
    assert (tmp_path / "notes").exists() and (tmp_path / "2999-01-01").exists()
