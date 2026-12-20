# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi - MIT License
"""Tests for the MediaPipe backend layer (no webcam, no real models needed):  pytest -q"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vision_engine as ve
from vision_engine import LEFT_EYE_EAR, RIGHT_EYE_EAR, VisionEngine


# ------------------------------------------------------------------ helpers
def synthetic_face(open_ratio=0.3):
    """478 normalised landmarks with plausible eye geometry (everything else random but fixed)."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.3, 0.7, (478, 2)).astype(np.float32)
    for idx, cx in ((LEFT_EYE_EAR, 0.40), (RIGHT_EYE_EAR, 0.60)):
        p1, p2, p3, p4, p5, p6 = idx
        pts[p1] = (cx - 0.04, 0.40)
        pts[p4] = (cx + 0.04, 0.40)
        pts[p2] = (cx - 0.015, 0.40 - open_ratio * 0.04)
        pts[p3] = (cx + 0.015, 0.40 - open_ratio * 0.04)
        pts[p6] = (cx - 0.015, 0.40 + open_ratio * 0.04)
        pts[p5] = (cx + 0.015, 0.40 + open_ratio * 0.04)
    return pts


class FakeBackend:
    name = "fake"
    contour_edges = np.zeros((0, 2), dtype=np.int32)

    def __init__(self, face=None, pose=None):
        self._face, self._pose = face, pose

    def face(self, rgb, ts):
        return self._face

    def pose(self, rgb, ts):
        return self._pose

    def close(self):
        pass


def frame(w=640, h=480):
    return np.full((h, w, 3), 100, np.uint8)


# ------------------------------------------------------------------ VisionEngine with injected backend
def test_engine_scales_normalised_landmarks_and_computes_ear():
    eng = VisionEngine(backend=FakeBackend(face=synthetic_face(0.3)))
    raw = eng.process(frame(640, 480), ts=1.0)
    assert raw.face_found and raw.face_px.shape == (478, 2)
    assert raw.face_px[:, 0].max() <= 640 and raw.face_px[:, 1].max() <= 480
    # normalised eye height is scaled by 480 px and width by 640 px: 0.30 * 480 / 640 = 0.225
    assert abs(raw.ear - 0.225) < 0.005


def test_engine_no_face_and_no_pose():
    eng = VisionEngine(backend=FakeBackend())
    raw = eng.process(frame(), ts=1.0)
    assert not raw.face_found and not raw.pose_found and raw.face_px is None


def test_engine_pose_neck_ratio_and_shoulder_tilt():
    pose = np.zeros((33, 3), np.float32)
    pose[ve.P_NOSE] = (0.5, 0.3, 0.9)
    pose[ve.P_LSH] = (0.6, 0.6, 0.9)      # normalised
    pose[ve.P_RSH] = (0.4, 0.6, 0.9)
    eng = VisionEngine(backend=FakeBackend(pose=pose))
    raw = eng.process(frame(640, 480), ts=1.0)
    assert raw.pose_found
    # (shoulder mid y - nose y) / shoulder width = (288 - 144) / 128
    assert raw.neck_ratio == pytest.approx((0.6 * 480 - 0.3 * 480) / (0.2 * 640), rel=1e-3)
    assert abs(raw.shoulder_tilt) < 1e-3


def test_engine_low_visibility_pose_is_ignored():
    pose = np.zeros((33, 3), np.float32)
    pose[:, 2] = 0.1
    raw = VisionEngine(backend=FakeBackend(pose=pose)).process(frame(), ts=1.0)
    assert raw.pose_px is not None and not raw.pose_found


def test_draw_with_empty_contour_table_does_not_crash():
    eng = VisionEngine(backend=FakeBackend(face=synthetic_face()))
    raw = eng.process(frame(), ts=1.0)
    from config import Profile
    img = eng.draw(frame(), raw, ve.compute_metrics(raw, Profile()), mirror=True, show_mesh=True)
    assert img.shape == (480, 640, 3)


# ------------------------------------------------------------------ Tasks adapter (fake landmarkers)
class _LM:
    def __init__(self, x, y, v=None):
        self.x, self.y, self.visibility = x, y, v


class _Landmarker:
    def __init__(self, result):
        self.result, self.stamps = result, []

    def detect_for_video(self, image, ms):
        self.stamps.append(ms)
        return self.result

    def close(self):
        pass


def _tasks_backend(face_result, pose_result):
    b = object.__new__(ve._TasksBackend)
    mp = types.SimpleNamespace(Image=lambda image_format, data: ("img", data.shape),
                               ImageFormat=types.SimpleNamespace(SRGB=1))
    b._mp, b._face_ms, b._pose_ms = mp, -1, -1
    b.face_model = _Landmarker(types.SimpleNamespace(face_landmarks=face_result))
    b.pose_model = _Landmarker(types.SimpleNamespace(pose_landmarks=pose_result))
    b.contour_edges = np.zeros((0, 2), dtype=np.int32)
    return b


def test_tasks_backend_face_and_pose_conversion():
    face = [[_LM(0.1 * i % 1, 0.2) for i in range(478)]]
    pose = [[_LM(0.5, 0.5, 0.8) for _ in range(33)]]
    b = _tasks_backend(face, pose)
    rgb = np.zeros((48, 64, 3), np.uint8)
    f = b.face(rgb, 1.0)
    p = b.pose(rgb, 1.0)
    assert f.shape == (478, 2) and p.shape == (33, 3)
    assert p[0, 2] == pytest.approx(0.8)


def test_tasks_backend_none_visibility_becomes_zero_and_empty_results_are_none():
    b = _tasks_backend([], [[_LM(0.5, 0.5, None) for _ in range(33)]])
    rgb = np.zeros((48, 64, 3), np.uint8)
    assert b.face(rgb, 1.0) is None
    assert (b.pose(rgb, 1.0)[:, 2] == 0).all()
    b2 = _tasks_backend([], [])
    assert b2.pose(rgb, 1.0) is None


def test_tasks_backend_timestamps_strictly_increase_even_if_clock_repeats():
    b = _tasks_backend([], [])
    rgb = np.zeros((48, 64, 3), np.uint8)
    for ts in (5.0, 5.0, 5.0005, 4.0):          # same time / going backwards
        b.face(rgb, ts)
        b.pose(rgb, ts)
    for stamps in (b.face_model.stamps, b.pose_model.stamps):
        assert all(b2 > a for a, b2 in zip(stamps, stamps[1:]))


def test_tasks_backend_without_pose_model_returns_none():
    b = _tasks_backend([], [])
    b.pose_model = None
    assert b.pose(np.zeros((4, 4, 3), np.uint8), 1.0) is None


# ------------------------------------------------------------------ backend selection
def _fake_mediapipe(monkeypatch, solutions, tasks):
    mod = types.ModuleType("mediapipe")
    mod.__version__ = "x"
    if solutions:
        mod.solutions = types.SimpleNamespace(face_mesh=object())
    if tasks:
        mod.tasks = object()
    monkeypatch.setitem(sys.modules, "mediapipe", mod)
    monkeypatch.setattr(ve, "_LegacyBackend", lambda *a, **k: "legacy")
    monkeypatch.setattr(ve, "_TasksBackend", lambda *a, **k: "tasks")


def test_create_backend_prefers_legacy_when_available(monkeypatch):
    _fake_mediapipe(monkeypatch, solutions=True, tasks=True)
    assert ve.create_backend() == "legacy"


def test_create_backend_falls_back_to_tasks_when_solutions_removed(monkeypatch):
    _fake_mediapipe(monkeypatch, solutions=False, tasks=True)     # == mediapipe >= 0.10.22
    assert ve.create_backend() == "tasks"


def test_create_backend_reports_clear_error_when_nothing_available(monkeypatch):
    _fake_mediapipe(monkeypatch, solutions=False, tasks=False)
    with pytest.raises(RuntimeError, match="mediapipe==0.10.21"):
        ve.create_backend()


# ------------------------------------------------------------------ model download
class _Resp:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def read(self, n):
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ensure_model_downloads_once_and_reuses(tmp_path, monkeypatch):
    monkeypatch.setattr(ve, "MODEL_DIRS", [tmp_path / "m1", tmp_path / "m2"])
    calls, msgs = [], []
    monkeypatch.setattr(ve.urllib.request, "urlopen",
                        lambda url, timeout=0: (calls.append(url), _Resp(b"x" * 200_000))[1])
    p1 = ve.ensure_model("face_landmarker.task", msgs.append)
    p2 = ve.ensure_model("face_landmarker.task", msgs.append)
    assert p1 == p2 and p1.stat().st_size == 200_000
    assert len(calls) == 1 and len(msgs) == 1           # second call reuses the file
    assert not list((tmp_path / "m1").glob("*.part"))   # no temp file left behind


def test_ensure_model_finds_manually_placed_file_without_network(tmp_path, monkeypatch):
    manual = tmp_path / "m2"
    manual.mkdir()
    (manual / "pose_landmarker_lite.task").write_bytes(b"y" * 150_000)
    monkeypatch.setattr(ve, "MODEL_DIRS", [tmp_path / "m1", manual])
    monkeypatch.setattr(ve.urllib.request, "urlopen", lambda *a, **k: pytest.fail("must not download"))
    assert ve.ensure_model("pose_landmarker_lite.task") == manual / "pose_landmarker_lite.task"


def test_ensure_model_offline_gives_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(ve, "MODEL_DIRS", [tmp_path / "m1"])

    def boom(*a, **k):
        raise OSError("Name or service not known")
    monkeypatch.setattr(ve.urllib.request, "urlopen", boom)
    with pytest.raises(ve.ModelUnavailable) as e:
        ve.ensure_model("face_landmarker.task")
    text = str(e.value)
    assert "face_landmarker.task" in text and "storage.googleapis.com" in text and str(tmp_path) in text


def test_ensure_model_rejects_truncated_download(tmp_path, monkeypatch):
    monkeypatch.setattr(ve, "MODEL_DIRS", [tmp_path / "m1"])
    monkeypatch.setattr(ve.urllib.request, "urlopen", lambda *a, **k: _Resp(b"tiny"))
    with pytest.raises(ve.ModelUnavailable):
        ve.ensure_model("face_landmarker.task")
    assert not (tmp_path / "m1" / "face_landmarker.task").exists()
