# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""FocusGuard entry point.

    python main.py                 start the app
    python main.py --start         start and begin monitoring immediately
    python main.py --minimized     start hidden in the system tray
    python main.py --check         diagnose the installation (Python version, packages, camera)
    python main.py --version       show version, author and license
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import signal
import sys
import tempfile
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config import APP_NAME, LOG_DIR, SIGNATURE, Settings, ensure_dirs

REQUIRED = [("numpy", "numpy"), ("cv2", "mediapipe (provides OpenCV)"), ("mediapipe", "mediapipe"),
            ("PySide6", "PySide6"), ("mss", "mss"), ("pygame", "pygame"), ("psutil", "psutil")]
FIX = ("\nHow to fix it:\n"
       "  Linux / macOS :  ./install.sh      then      ./run.sh\n"
       "  Windows       :  double-click install.bat   then   run.bat\n"
       "See INSTALL.md for every distribution and manual steps.\n")


def check_environment(verbose: bool = False) -> bool:
    """Friendly diagnosis instead of a raw ModuleNotFoundError traceback."""
    problems = []
    v = sys.version_info
    if verbose:
        print(SIGNATURE)
        print(f"Python {v.major}.{v.minor}.{v.micro} at {sys.executable}")
    if v >= (3, 13) or v < (3, 10):
        problems.append(f"Python {v.major}.{v.minor} is not supported by MediaPipe. Use Python 3.10-3.12 "
                        "(the installer sets up Python 3.12 automatically).")
    for module, package in REQUIRED:
        found = importlib.util.find_spec(module) is not None
        if verbose:
            print(f"  [{'ok' if found else 'MISSING'}] {package}")
        if not found:
            problems.append(f"Missing package: {package}")
    if problems:
        print("\nFocusGuard cannot start yet:\n  - " + "\n  - ".join(problems) + FIX, file=sys.stderr)
        return False
    return True


def check_camera() -> None:
    import cv2
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        print(f"  camera index {idx}: {'working' if ok else 'not available'}")


def setup_logging() -> None:
    ensure_dirs()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_h = RotatingFileHandler(LOG_DIR / "focusguard.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    file_h.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[file_h, console])


def main() -> int:
    parser = argparse.ArgumentParser(description="FocusGuard: AI focus & posture monitor")
    parser.add_argument("--start", action="store_true", help="begin monitoring on launch")
    parser.add_argument("--minimized", action="store_true", help="start hidden in the system tray")
    parser.add_argument("--check", action="store_true", help="diagnose the installation and camera")
    parser.add_argument("--version", action="store_true", help="show version, author and license")
    args = parser.parse_args()
    if args.version:
        print(SIGNATURE)
        return 0
    if args.check:
        ok = check_environment(verbose=True)
        if ok:
            check_camera()
        return 0 if ok else 1
    if not check_environment():
        return 1
    setup_logging()
    log = logging.getLogger("focusguard")
    log.info(SIGNATURE)

    from PySide6.QtCore import QLockFile, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)          # keep running in the tray when the window is closed

    # Only one instance: two apps fighting over the webcam helps nobody.
    lock = QLockFile(str(Path(tempfile.gettempdir()) / "focusguard.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(100):
        QMessageBox.warning(None, APP_NAME, "FocusGuard is already running (check the system tray).")
        return 1

    from adaptive_memory import AdaptiveMemory
    from system_utils import cleanup_old_incidents
    from ui_dashboard import MainWindow
    from workers import MonitorController

    settings = Settings.load()
    memory = AdaptiveMemory()
    profile = memory.load_profile(settings.profile_name)
    try:
        memory.backup_daily(settings.daily_backup_keep)
        removed = cleanup_old_incidents(settings.incidents_dir, settings.retention_days)
        if removed:
            log.info("Removed %d old incident folder(s)", removed)
    except Exception:
        log.exception("Startup maintenance failed")

    ctrl = MonitorController(settings, memory, profile)
    win = MainWindow(ctrl, settings, memory)
    if not (args.minimized or settings.start_minimized):
        win.show()
    elif not win.tray.isVisible():
        win.show()                                 # no tray available: never start invisible
    if args.start or settings.auto_start_monitoring:
        QTimer.singleShot(400, ctrl.start)

    # Daily backup + retention while the app stays open for days.
    maint = QTimer(interval=3_600_000)
    maint.timeout.connect(lambda: (memory.backup_daily(settings.daily_backup_keep),
                                   cleanup_old_incidents(settings.incidents_dir, settings.retention_days)))
    maint.start()

    signal.signal(signal.SIGINT, lambda *_: win.quit_app())   # Ctrl+C in the terminal
    tick = QTimer(interval=500)
    tick.timeout.connect(lambda: None)                         # lets Python handle signals
    tick.start()

    code = app.exec()
    lock.unlock()
    return code


if __name__ == "__main__":
    sys.exit(main())
