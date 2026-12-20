# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Pre-event rolling buffer + asynchronous incident writer.

FrameRing    keeps the last N seconds of webcam frames in RAM as JPEG bytes (about 40 KB each),
             so a 10 s / 30 fps buffer costs roughly 12 MB instead of ~280 MB of raw frames.
IncidentRecorder (Thread 4) writes screenshot, webcam photo, metadata and the MP4 video off the
             hot path, so disk I/O never drops frames:
                 incidents/YYYY-MM-DD/YYYYMMDD_HHMMSS_screen.png | _cam.jpg | _incident.mp4 | _event.json
             The video starts with the buffered pre-event frames and then continues live.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import SIGNATURE, Settings

log = logging.getLogger("focusguard.recorder")


class FrameRing:
    """Circular RAM buffer (collections.deque) of (timestamp, jpeg_bytes)."""

    def __init__(self, seconds: float = 10, fps: int = 30):
        self._lock = threading.Lock()
        self.seconds = seconds
        self._d: deque = deque(maxlen=int(seconds * max(fps, 30) * 2) + 10)   # hard safety cap

    def resize(self, seconds: float, fps: int) -> None:
        with self._lock:
            self.seconds = seconds
            self._d = deque(self._d, maxlen=int(seconds * max(fps, 30) * 2) + 10)

    def push(self, ts: float, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        with self._lock:
            self._d.append((ts, buf.tobytes()))
            while self._d and ts - self._d[0][0] > self.seconds:
                self._d.popleft()

    def snapshot(self) -> List[Tuple[float, bytes]]:
        with self._lock:
            return list(self._d)


def grab_screen(sct) -> Optional[Tuple[bytes, tuple]]:
    """Grab every monitor with an `mss` instance created in the calling thread."""
    try:
        shot = sct.grab(sct.monitors[0])
        return shot.rgb, shot.size
    except Exception:
        log.exception("Screenshot failed")
        return None


class IncidentRecorder(threading.Thread):
    def __init__(self, settings: Settings):
        super().__init__(daemon=True, name="IncidentWriter")
        self.s = settings
        self.q: queue.Queue = queue.Queue(maxsize=600)
        self._active = False
        self._t0 = 0.0
        self.fps = 30.0

    # ------------------------------------------------------------- called from other threads
    def begin(self, kind: str, reason: str, info: dict, pre_frames: list, screen, cam_frame) -> dict:
        """Start an incident. Returns the file paths immediately (the writes happen asynchronously)."""
        now = datetime.now()
        day_dir = Path(self.s.incidents_dir) / now.strftime("%Y-%m-%d")
        stamp = now.strftime("%Y%m%d_%H%M%S")
        paths = {k: str(day_dir / f"{stamp}_{v}") for k, v in
                 dict(screen="screen.png", cam="cam.jpg", video="incident.mp4", meta="event.json").items()}
        paths["dir"] = str(day_dir)
        self._t0 = time.time()
        self._active = bool(self.s.save_video)
        meta = dict(generator=SIGNATURE, time=now.isoformat(timespec="seconds"), kind=kind, reason=reason,
                    metrics=info)
        try:
            self.q.put(("begin", paths, meta, pre_frames, screen, cam_frame), timeout=2)
        except queue.Full:
            log.error("Recorder queue full; incident not saved")
            self._active = False
        return paths

    def feed(self, frame: np.ndarray, ts: float) -> None:
        """Called by the capture thread for every live frame while an incident is recording."""
        if not self._active:
            return
        limit = (self.s.max_incident_seconds if self.s.record_mode == "until_dismiss"
                 else min(self.s.post_trigger_seconds, self.s.max_incident_seconds))
        if time.time() - self._t0 >= limit:
            self.end()
            return
        try:
            self.q.put_nowait(("frame", frame))
        except queue.Full:
            pass                                    # drop a frame rather than block capture

    def end(self) -> None:
        if self._active:
            self._active = False
            try:
                self.q.put(("end",), timeout=1)
            except queue.Full:
                pass

    def on_dismiss(self) -> None:
        if self.s.record_mode == "until_dismiss":
            self.end()

    def shutdown(self) -> None:
        self.end()
        self.q.put(("stop",))

    # ------------------------------------------------------------- writer thread
    def run(self) -> None:
        writer, size = None, None
        while True:
            item = self.q.get()
            kind = item[0]
            if kind == "stop":
                break
            try:
                if kind == "begin":
                    if writer is not None:
                        writer.release()
                    writer, size = self._handle_begin(item)
                elif kind == "frame" and writer is not None:
                    f = item[1]
                    if (f.shape[1], f.shape[0]) != size:
                        f = cv2.resize(f, size)
                    writer.write(f)
                elif kind == "end" and writer is not None:
                    writer.release()
                    writer = None
            except Exception:
                log.exception("Incident writer error")
        if writer is not None:
            writer.release()

    def _handle_begin(self, item):
        _, paths, meta, pre, screen, cam = item
        Path(paths["dir"]).mkdir(parents=True, exist_ok=True)
        if self.s.save_screenshot and screen:
            import mss.tools
            mss.tools.to_png(screen[0], screen[1], output=paths["screen"])
        if self.s.save_cam_photo and cam is not None:
            cv2.imwrite(paths["cam"], cam, [cv2.IMWRITE_JPEG_QUALITY, 92])
        Path(paths["meta"]).write_text(json.dumps(meta, indent=2), "utf-8")
        if not self.s.save_video:
            return None, None
        first = cv2.imdecode(np.frombuffer(pre[0][1], np.uint8), cv2.IMREAD_COLOR) if pre else cam
        if first is None:
            return None, None
        h, w = first.shape[:2]
        fps = self.fps
        if len(pre) >= 2 and pre[-1][0] > pre[0][0]:
            fps = max(5.0, min(60.0, (len(pre) - 1) / (pre[-1][0] - pre[0][0])))
        writer = cv2.VideoWriter(paths["video"], cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            log.error("Could not open video writer for %s", paths["video"])
            self._active = False
            return None, None
        for _, buf in pre:                          # flush the pre-event buffer first
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                writer.write(img)
        return writer, (w, h)
