# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Persistent local memory: SQLite database + automatic daily JSON backups + adaptive learning.

Tables: events (every alert + user feedback), sessions, profiles (baseline + learned offsets).
Nothing ever leaves the machine.
"""
from __future__ import annotations

import csv
import json
import logging
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from config import (SIGNATURE, BACKUP_DIR, DB_PATH, EYE_DECAY, EYE_STEP, MAX_EYE_OFFSET, MAX_PITCH_OFFSET,
                    PITCH_DECAY, PITCH_STEP, Profile)

log = logging.getLogger("focusguard.memory")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, iso TEXT, profile TEXT, kind TEXT, reason TEXT,
    ear_value REAL, openness REAL, closure_duration REAL, head_pitch REAL, pitch_delta REAL,
    ambient_light REAL, time_of_day TEXT, hour INTEGER,
    feedback TEXT DEFAULT 'pending', incident_dir TEXT);
CREATE TABLE IF NOT EXISTS sessions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, profile TEXT, start_ts REAL, end_ts REAL,
    monitored_seconds REAL DEFAULT 0, focused_seconds REAL DEFAULT 0,
    warnings INTEGER DEFAULT 0, blinks INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS profiles(name TEXT PRIMARY KEY, data TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS calibrations(
    id INTEGER PRIMARY KEY AUTOINCREMENT, profile TEXT, ts REAL,
    baseline_ear REAL, baseline_pitch REAL, baseline_light REAL);
CREATE INDEX IF NOT EXISTS idx_events_iso ON events(iso);
"""


def apply_learning(profile: Profile, kind: str, false_positive: bool, hour: int) -> str:
    """Conservative feedback loop. Mutates `profile`, returns a human-readable summary.

    * Wrong Alert  -> raise the matching tolerance a small step (capped) and remember the hour of day.
    * Confirmed    -> relax tolerance slightly back toward the default so it never drifts to 'never alerts'.
    """
    if false_positive:
        profile.false_positive_count += 1
        profile.hourly_fp[str(hour)] = profile.hourly_fp.get(str(hour), 0) + 1
        if kind == "eyes":
            profile.learned_eye_offset = round(min(MAX_EYE_OFFSET, profile.learned_eye_offset + EYE_STEP), 4)
            return f"Learned: eye-closure tolerance now +{profile.learned_eye_offset * 100:.1f} points."
        if kind.startswith("head"):
            profile.learned_pitch_offset = round(min(MAX_PITCH_OFFSET, profile.learned_pitch_offset + PITCH_STEP), 3)
            return f"Learned: head-tilt tolerance now +{profile.learned_pitch_offset:.1f}°."
        return "Feedback saved."
    profile.confirmed_count += 1
    profile.learned_eye_offset = round(max(0.0, profile.learned_eye_offset - EYE_DECAY), 4)
    profile.learned_pitch_offset = round(max(0.0, profile.learned_pitch_offset - PITCH_DECAY), 3)
    return "Alert confirmed."


class AdaptiveMemory:
    def __init__(self, db_path: Optional[Path] = None, backup_dir: Optional[Path] = None):
        self.db_path = Path(db_path or DB_PATH)
        self.backup_dir = Path(backup_dir or BACKUP_DIR)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _run(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _rows(self, sql: str, params: tuple = ()) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # ------------------------------------------------------------------ profiles
    def load_profile(self, name: str = "default") -> Profile:
        rows = self._rows("SELECT data FROM profiles WHERE name=?", (name,))
        if rows:
            try:
                return Profile.from_json(rows[0]["data"])
            except Exception:
                log.exception("Corrupt profile %s, starting fresh", name)
        return Profile(name=name)

    def save_profile(self, profile: Profile) -> None:
        self._run("INSERT OR REPLACE INTO profiles(name, data, updated) VALUES(?,?,?)",
                  (profile.name, profile.to_json(), time.time()))

    def list_profiles(self) -> List[str]:
        return [r["name"] for r in self._rows("SELECT name FROM profiles ORDER BY name")]

    def log_calibration(self, p: Profile) -> None:
        self._run("INSERT INTO calibrations(profile, ts, baseline_ear, baseline_pitch, baseline_light) "
                  "VALUES(?,?,?,?,?)", (p.name, time.time(), p.baseline_ear, p.baseline_head_pitch,
                                        p.baseline_lighting))

    def reset_learning(self, profile: Profile) -> Profile:
        """'Reset Learned Memory': clears offsets and history, keeps the calibration baseline."""
        profile.learned_eye_offset = profile.learned_pitch_offset = 0.0
        profile.false_positive_count = profile.confirmed_count = 0
        profile.hourly_fp = {}
        self.save_profile(profile)
        self._run("UPDATE events SET feedback='pending' WHERE profile=? AND feedback='false_positive'",
                  (profile.name,))
        return profile

    # ------------------------------------------------------------------ events
    def log_event(self, profile: str, kind: str, reason: str, snap: dict, incident_dir: str = "") -> int:
        """Store the exact metric snapshot at the moment of the trigger."""
        now = datetime.now()
        cur = self._run(
            "INSERT INTO events(ts, iso, profile, kind, reason, ear_value, openness, closure_duration,"
            " head_pitch, pitch_delta, ambient_light, time_of_day, hour, incident_dir)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now.timestamp(), now.isoformat(timespec="seconds"), profile, kind, reason,
             snap.get("ear_value", 0.0), snap.get("openness", 0.0), snap.get("closure_duration", 0.0),
             snap.get("head_pitch", 0.0), snap.get("pitch_delta", 0.0), snap.get("ambient_light", 0.0),
             now.strftime("%H:%M:%S"), now.hour, incident_dir))
        return int(cur.lastrowid)

    def set_feedback(self, event_id: int, feedback: str) -> None:
        self._run("UPDATE events SET feedback=? WHERE id=?", (feedback, event_id))

    def recent_events(self, profile: str, limit: int = 200) -> List[dict]:
        return self._rows("SELECT * FROM events WHERE profile=? ORDER BY id DESC LIMIT ?", (profile, limit))

    def daily_summary(self, profile: str, days: int = 7) -> List[dict]:
        out = []
        today = date.today()
        for i in range(days - 1, -1, -1):
            d = today - timedelta(days=i)
            counts = {r["feedback"]: r["n"] for r in self._rows(
                "SELECT feedback, COUNT(*) AS n FROM events WHERE substr(iso,1,10)=? AND profile=? "
                "GROUP BY feedback", (d.isoformat(), profile))}
            fp = counts.get("false_positive", 0)
            out.append(dict(day=d.isoformat(), label=d.strftime("%a %d"), total=sum(counts.values()),
                            false_positive=fp, confirmed=sum(counts.values()) - fp))
        return out

    def today_stats(self, profile: str) -> dict:
        start = datetime.combine(date.today(), datetime.min.time()).timestamp()
        r = self._rows("SELECT COALESCE(SUM(monitored_seconds),0) AS mon, COALESCE(SUM(focused_seconds),0) AS foc,"
                       " COALESCE(SUM(warnings),0) AS warn FROM sessions WHERE profile=? AND start_ts>=?",
                       (profile, start))[0]
        return dict(monitored=r["mon"], focused=r["foc"], warnings=r["warn"])

    # ------------------------------------------------------------------ sessions
    def start_session(self, profile: str) -> int:
        return int(self._run("INSERT INTO sessions(profile, start_ts, end_ts) VALUES(?,?,?)",
                             (profile, time.time(), time.time())).lastrowid)

    def update_session(self, sid: int, monitored: float, focused: float, warnings: int, blinks: int) -> None:
        self._run("UPDATE sessions SET end_ts=?, monitored_seconds=?, focused_seconds=?, warnings=?, blinks=? "
                  "WHERE id=?", (time.time(), monitored, focused, warnings, blinks, sid))

    # ------------------------------------------------------------------ backup / export
    def backup_daily(self, keep: int = 14, force: bool = False) -> Path:
        """Write data/backups/focusguard_backup_YYYY-MM-DD.json (once per day unless forced)."""
        path = self.backup_dir / f"focusguard_backup_{date.today().isoformat()}.json"
        if path.exists() and not force:
            return path
        payload = {
            "generator": SIGNATURE, "version": 1, "created": datetime.now().isoformat(timespec="seconds"),
            "profiles": self._rows("SELECT * FROM profiles"),
            "events": self._rows("SELECT * FROM events ORDER BY id DESC LIMIT 5000"),
            "sessions": self._rows("SELECT * FROM sessions ORDER BY id DESC LIMIT 1000"),
            "calibrations": self._rows("SELECT * FROM calibrations ORDER BY id DESC LIMIT 200"),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1), "utf-8")
        tmp.replace(path)
        for old in sorted(self.backup_dir.glob("focusguard_backup_*.json"))[:-keep]:
            old.unlink(missing_ok=True)
        return path

    def restore_from_backup(self, path: Path) -> int:
        """Merge a JSON backup: profiles are replaced, events are added if not already present."""
        data = json.loads(Path(path).read_text("utf-8"))
        n = 0
        for p in data.get("profiles", []):
            self._run("INSERT OR REPLACE INTO profiles(name, data, updated) VALUES(?,?,?)",
                      (p["name"], p["data"], p.get("updated", time.time())))
            n += 1
        for e in data.get("events", []):
            if not self._rows("SELECT 1 FROM events WHERE ts=? AND kind=?", (e["ts"], e["kind"])):
                cols = [c for c in e if c != "id"]
                self._run(f"INSERT INTO events({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                          tuple(e[c] for c in cols))
                n += 1
        return n

    def export_csv(self, path: Path, profile: str) -> int:
        rows = self._rows("SELECT * FROM events WHERE profile=? ORDER BY id", (profile,))
        with open(path, "w", newline="", encoding="utf-8") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        return len(rows)
