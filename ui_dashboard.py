# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Main window: live monitor, history & insights, settings, system-tray integration."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTime, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
                             QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar,
                             QPushButton, QScrollArea, QSlider, QSpinBox, QSystemTrayIcon, QTableWidget,
                             QTableWidgetItem, QTabWidget, QTimeEdit, QToolButton, QVBoxLayout, QWidget)

from adaptive_memory import AdaptiveMemory
from calibration import PROMPT
from config import (APP_NAME, APP_VERSION, AUTHOR, BACKUP_DIR, COPYRIGHT_NOTICE, LICENSE_NAME,
                    SIGNATURE, Settings)
from system_utils import ResourceMonitor, describe_compute, detect_hardware, set_autostart
from workers import MonitorController

log = logging.getLogger("focusguard.ui")

STATUS_COLORS = {"FOCUSED": "#22c55e", "WARNING": "#ef4444", "COOLDOWN": "#f59e0b", "PAUSED": "#6b7280",
                 "AWAY": "#3b82f6", "CALIBRATING": "#a855f7", "STOPPED": "#4b5563"}

STYLE = """
QWidget{background:#111827;color:#e5e7eb;font-size:13px;}
QMainWindow,QTabWidget::pane{border:0;}
QTabBar::tab{background:#1f2937;padding:9px 20px;border-top-left-radius:8px;border-top-right-radius:8px;margin-right:2px;}
QTabBar::tab:selected{background:#374151;color:white;}
QPushButton,QToolButton{background:#374151;border:0;border-radius:8px;padding:9px 16px;font-weight:600;}
QPushButton:hover,QToolButton:hover{background:#4b5563;}
QPushButton#primary{background:#16a34a;}QPushButton#primary:hover{background:#22c55e;}
QPushButton#danger{background:#b91c1c;}QPushButton#danger:hover{background:#dc2626;}
QGroupBox{border:1px solid #374151;border-radius:10px;margin-top:14px;padding:12px;font-weight:700;}
QGroupBox::title{subcontrol-origin:margin;left:12px;padding:0 6px;}
QLineEdit,QSpinBox,QComboBox,QTimeEdit{background:#1f2937;border:1px solid #374151;border-radius:6px;padding:5px;}
QProgressBar{background:#1f2937;border:0;border-radius:6px;height:14px;text-align:center;color:white;}
QProgressBar::chunk{background:#22c55e;border-radius:6px;}
QTableWidget{background:#1f2937;gridline-color:#374151;}
QHeaderView::section{background:#374151;padding:5px;border:0;}
QScrollArea{border:0;}
"""


def make_icon(color: str = "#22c55e") -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(4, 4, 56, 56)
    p.setBrush(QColor("white"))
    p.drawEllipse(18, 22, 28, 20)
    p.setBrush(QColor("#111827"))
    p.drawEllipse(26, 26, 12, 12)
    p.end()
    return QIcon(pm)


class Meter(QWidget):
    """Label + value + progress bar."""

    def __init__(self, title: str, maximum: int = 100):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        row = QHBoxLayout()
        self.title = QLabel(title)
        self.value = QLabel("-")
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self.title)
        row.addWidget(self.value)
        self.bar = QProgressBar()
        self.bar.setRange(0, maximum)
        self.bar.setTextVisible(False)
        lay.addLayout(row)
        lay.addWidget(self.bar)

    def set(self, v: float, text: str, color: str = "#22c55e", maximum: float = None) -> None:
        if maximum:
            self.bar.setMaximum(int(maximum))
        self.bar.setValue(int(max(0, min(self.bar.maximum(), v))))
        self.value.setText(text)
        self.bar.setStyleSheet(f"QProgressBar::chunk{{background:{color};border-radius:6px;}}")


class BarChart(QWidget):
    """Alerts per day: red = confirmed, grey = false positives."""

    def __init__(self):
        super().__init__()
        self.data = []
        self.setMinimumHeight(170)

    def set_data(self, data: list) -> None:
        self.data = data
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.data:
            return
        w, h = self.width(), self.height() - 28
        top = max(1, max(d["total"] for d in self.data))
        slot = w / len(self.data)
        for i, d in enumerate(self.data):
            x = i * slot + slot * 0.2
            bw = slot * 0.6
            ch = d["confirmed"] / top * (h - 18)
            fh = d["false_positive"] / top * (h - 18)
            p.fillRect(QRectF(x, h - ch, bw, ch), QColor("#ef4444"))
            p.fillRect(QRectF(x, h - ch - fh, bw, fh), QColor("#6b7280"))
            p.setPen(QPen(QColor("#e5e7eb")))
            p.drawText(QRectF(x - 6, h - ch - fh - 16, bw + 12, 14), Qt.AlignmentFlag.AlignCenter.value,
                       str(d["total"]) if d["total"] else "")
            p.drawText(QRectF(i * slot, h + 6, slot, 18), Qt.AlignmentFlag.AlignCenter.value, d["label"])


class MainWindow(QMainWindow):
    def __init__(self, ctrl: MonitorController, settings: Settings, memory: AdaptiveMemory):
        super().__init__()
        self.ctrl, self.s, self.memory = ctrl, settings, memory
        self._really_quit = False
        self._calibrating = False
        self._got_frame = False
        self._status = "STOPPED"
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION} - by {AUTHOR}")
        self.setWindowIcon(make_icon())
        self.resize(1180, 780)
        self.setStyleSheet(STYLE)
        self.resmon = ResourceMonitor()
        self.hw = detect_hardware()

        tabs = QTabWidget()
        tabs.addTab(self._build_monitor(), "Monitor")
        tabs.addTab(self._build_history(), "History && Insights")
        tabs.addTab(self._build_settings(), "Settings")
        tabs.currentChanged.connect(lambda i: self.refresh_history() if i == 1 else None)
        self.setCentralWidget(tabs)
        self._build_tray()
        footer = QLabel(f"{APP_NAME} v{APP_VERSION}  |  {COPYRIGHT_NOTICE}  |  {LICENSE_NAME}")
        footer.setStyleSheet("color:#9ca3af;")
        self.statusBar().addPermanentWidget(footer)
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction("About FocusGuard", self.show_about)

        ctrl.frame_ready.connect(self.on_frame)
        ctrl.notification.connect(self.on_notification)
        ctrl.calibration_progress.connect(lambda v: self.cal_bar.setValue(int(v * 100)))
        ctrl.calibration_finished.connect(self.on_calibration_finished)
        ctrl.monitoring_changed.connect(self.on_monitoring_changed)
        ctrl.profile_updated.connect(lambda _p: self.update_learned_label())
        ctrl.info_message.connect(self.on_info)
        ctrl.camera_status.connect(self.on_camera_status)
        ctrl.error.connect(self.on_error)

        self.res_timer = QTimer(self, interval=1000, timeout=lambda: self.res_label.setText(self.resmon.text()))
        self.res_timer.start()
        self.update_learned_label()
        self.set_status("STOPPED")

    # =================================================================== Monitor tab
    def _build_monitor(self) -> QWidget:
        root = QWidget()
        lay = QHBoxLayout(root)
        # left: preview
        left = QVBoxLayout()
        self.preview = QLabel("Press  Start Monitoring  to begin")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 480)
        self.preview.setStyleSheet("background:#000;border:2px solid #374151;border-radius:10px;")
        self.cal_label = QLabel("")
        self.cal_label.setStyleSheet("color:#c084fc;font-weight:700;")
        self.cal_bar = QProgressBar()
        self.cal_bar.setVisible(False)
        self.res_label = QLabel("")
        self.compute_label = QLabel(describe_compute(self.hw))
        self.compute_label.setStyleSheet("color:#9ca3af;")
        self.compute_label.setWordWrap(True)
        left.addWidget(self.preview, 1)
        left.addWidget(self.cal_label)
        left.addWidget(self.cal_bar)
        left.addWidget(self.res_label)
        left.addWidget(self.compute_label)
        lay.addLayout(left, 3)

        # right: telemetry + controls
        right = QVBoxLayout()
        self.badge = QLabel("STOPPED")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.badge)
        self.m_eye = Meter("Eye openness")
        self.m_timer = Meter("Eyes-closed timer")
        self.m_pitch = Meter("Head pitch (down +)")
        self.m_posture = Meter("Neck / posture", 120)
        for m in (self.m_eye, self.m_timer, self.m_pitch, self.m_posture):
            right.addWidget(m)
        self.info = QLabel("")
        self.info.setStyleSheet("color:#9ca3af;")
        self.info.setWordWrap(True)
        right.addWidget(self.info)
        self.warn = QLabel("")
        self.warn.setStyleSheet("color:#fbbf24;")
        self.warn.setWordWrap(True)
        right.addWidget(self.warn)
        right.addStretch(1)

        self.btn_start = QPushButton("Start Monitoring")
        self.btn_start.setObjectName("primary")
        self.btn_start.clicked.connect(self.toggle_monitoring)
        self.btn_cal = QPushButton("Calibrate")
        self.btn_cal.clicked.connect(self.start_calibration)
        self.btn_pause = QToolButton()
        self.btn_pause.setText("Pause")
        self.btn_pause.setToolTip("Pause or snooze monitoring")
        self.btn_pause.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        menu.addAction("Pause until resumed", lambda: self.ctrl.pause(True))
        for mins in (5, 15, 30, 60):
            menu.addAction(f"Snooze {mins} min", lambda _c=False, m=mins: self.ctrl.snooze(m))
        menu.addAction("Resume monitoring", lambda: (self.ctrl.pause(False), self.ctrl.snooze(0)))
        self.btn_pause.setMenu(menu)
        btn_test = QPushButton("Test Alert")
        btn_test.clicked.connect(self.ctrl.test_alert)
        row = QHBoxLayout()
        row.addWidget(self.btn_cal)
        row.addWidget(self.btn_pause)
        row.addWidget(btn_test)
        right.addWidget(self.btn_start)
        right.addLayout(row)
        wrap = QWidget()
        wrap.setLayout(right)
        wrap.setFixedWidth(340)
        lay.addWidget(wrap)
        return root

    def set_status(self, status: str) -> None:
        self._status = status
        color = STATUS_COLORS.get(status, "#4b5563")
        self.badge.setText(status)
        self.badge.setStyleSheet(f"background:{color};color:white;font-size:24px;font-weight:900;"
                                 "border-radius:12px;padding:14px;")
        self.tray.setIcon(make_icon(color))

    def on_frame(self, img: QImage, t: dict) -> None:
        self._got_frame = True
        self.preview.setPixmap(QPixmap.fromImage(img).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        if t["status"] != self._status:
            self.set_status(t["status"])
        if not t["face"]:
            self.m_eye.set(0, "no face", "#6b7280")
            self.m_pitch.set(0, "-", "#6b7280")
        else:
            op = t["openness"]
            self.m_eye.set(min(op, 100), f"{op:.0f}%", "#22c55e" if t["closure"] < 0.5 else "#ef4444")
            pd = t["pitch_delta"]
            danger = pd >= t["pitch_limit"] * 0.7
            self.m_pitch.set(max(0, pd), f"{pd:+.0f}° / limit {t['pitch_limit']:.0f}°",
                             "#ef4444" if danger else "#22c55e", maximum=t["pitch_limit"])
        self.m_timer.set(t["eye_timer"], f"{t['eye_timer']:.0f} s / {t['eye_limit']:.0f} s",
                         "#ef4444" if t["eye_timer"] > 0 else "#22c55e", maximum=t["eye_limit"])
        if t["pose"]:
            nr = t["neck_rel"] * 100
            self.m_posture.set(nr, f"{nr:.0f}%", "#22c55e" if nr >= 80 else "#f59e0b")
        else:
            self.m_posture.set(0, "shoulders not visible", "#6b7280")
        cd = f" | cooldown {t['cooldown_left']:.0f}s" if t["cooldown_left"] > 0 else ""
        self.info.setText(f"EAR {t['ear']:.3f} | Yaw {t['yaw']:+.0f}° Roll {t['roll']:+.0f}° | "
                          f"Blinks/min {t['blinks_pm']} | Light {t['lighting']:.0%}\n"
                          f"Camera {t['fps_capture']:.0f} FPS | AI {t['fps_infer']:.0f} FPS{cd}")
        warns = []
        if not t["calibrated"]:
            warns.append("Not calibrated yet: press Calibrate for accurate % and degrees.")
        if t["low_light"]:
            warns.append("Low light: detection accuracy is reduced.")
        if not t["camera_ok"]:
            warns.append("Camera not responding.")
        self.warn.setText("\n".join(warns))

    # ---- actions
    def toggle_monitoring(self) -> None:
        if self.ctrl.running:
            self.ctrl.stop()
        else:
            self.ctrl.start()

    def on_monitoring_changed(self, running: bool) -> None:
        self._got_frame = False
        if running:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Starting the camera and the AI engine...\n"
                                 "(the very first start can take a few seconds)")
        self.btn_start.setText("Stop Monitoring" if running else "Start Monitoring")
        self.btn_start.setObjectName("danger" if running else "primary")
        self.btn_start.setStyleSheet("")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        self.act_toggle.setText("Stop monitoring" if running else "Start monitoring")
        if not running:
            self.set_status("STOPPED")
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Monitoring stopped")

    def start_calibration(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Calibrate")
        box.setText(PROMPT)
        box.setInformativeText("Calibration takes about 2 seconds after you press OK.")
        box.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Ok:
            return
        self._calibrating = True
        self.cal_bar.setValue(0)
        self.cal_bar.setVisible(True)
        self.cal_label.setText("Calibrating... sit steady and look at the camera")
        QTimer.singleShot(600, self.ctrl.calibrate)

    def on_calibration_finished(self, ok: bool, msg: str) -> None:
        self._calibrating = False
        self.cal_bar.setVisible(False)
        self.cal_label.setText("")
        self.statusBar().showMessage(msg, 15000)
        (QMessageBox.information if ok else QMessageBox.warning)(self, "Calibration", msg)
        self.update_learned_label()

    def on_camera_status(self, ok: bool, err: str) -> None:
        if ok or not err:
            return
        self.statusBar().showMessage(err, 5000)
        self.preview.setPixmap(QPixmap())       # never leave a frozen last frame on screen
        self.preview.setText(f"{err}\n\nCheck that:\n"
                             "- no other app (Zoom, Teams, browser) is using the camera\n"
                             "- camera access is allowed for this app in your system privacy settings\n"
                             "- the Camera index in Settings is right (0 = first camera)")

    def on_info(self, msg: str) -> None:
        self.statusBar().showMessage(msg, 8000)
        if self.ctrl.running and not self._got_frame:      # e.g. first-run model download
            self.preview.setText(msg)

    def on_error(self, msg: str) -> None:
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Monitoring could not start. See the message box.")
        QMessageBox.critical(self, APP_NAME, f"Monitoring stopped:\n\n{msg}")

    def on_notification(self, title: str, text: str) -> None:
        if self.tray.isVisible():
            self.tray.showMessage(title, text, QSystemTrayIcon.MessageIcon.Information, 8000)
        else:
            self.statusBar().showMessage(f"{title}: {text}", 10000)

    # =================================================================== History tab
    def _build_history(self) -> QWidget:
        root = QWidget()
        lay = QVBoxLayout(root)
        self.sum_label = QLabel("")
        self.sum_label.setStyleSheet("font-size:15px;font-weight:700;")
        self.chart = BarChart()
        legend = QLabel("<span style='color:#ef4444'>■</span> confirmed alerts &nbsp; "
                        "<span style='color:#6b7280'>■</span> wrong alerts (false positives)")
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Time", "Type", "Reason", "Eyes closed (s)", "Head pitch", "Light", "Feedback"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(self.open_incident)
        btns = QHBoxLayout()
        for text, fn in (("Refresh", self.refresh_history), ("Open incidents folder", self.open_incidents_root),
                         ("Export CSV...", self.export_csv)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addWidget(self.sum_label)
        lay.addWidget(self.chart)
        lay.addWidget(legend)
        lay.addWidget(QLabel("Recent alerts (double-click a row to open its incident folder):"))
        lay.addWidget(self.table, 1)
        lay.addLayout(btns)
        return root

    def refresh_history(self) -> None:
        name = self.s.profile_name
        st = self.memory.today_stats(name)
        pct = (st["focused"] / st["monitored"] * 100) if st["monitored"] > 1 else 0
        self.sum_label.setText(f"Today: {st['monitored'] / 60:.0f} min monitored | focus score {pct:.0f}% | "
                               f"{st['warnings']} alert(s)")
        self.chart.set_data(self.memory.daily_summary(name, 7))
        events = self.memory.recent_events(name, 200)
        self._events = events
        self.table.setRowCount(len(events))
        for r, e in enumerate(events):
            vals = [e["iso"].replace("T", " "), e["kind"], e["reason"], f"{e['closure_duration']:.0f}",
                    f"{e['pitch_delta']:+.0f}°", f"{e['ambient_light']:.0%}", e["feedback"]]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))
        self.table.resizeColumnsToContents()

    def open_incident(self, row: int, _col: int) -> None:
        d = self._events[row].get("incident_dir")
        if d and Path(d).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def open_incidents_root(self) -> None:
        Path(self.s.incidents_dir).mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.s.incidents_dir))

    def export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export events", "focusguard_events.csv", "CSV (*.csv)")
        if path:
            n = self.memory.export_csv(Path(path), self.s.profile_name)
            self.statusBar().showMessage(f"Exported {n} events", 6000)

    # =================================================================== Settings tab
    def _build_settings(self) -> QWidget:
        # (label, attribute, kind, options)
        sections = [
            ("Detection", [
                ("Sensitivity", "sensitivity", "choice", ["Low", "Medium", "High"]),
                ("Eyes-closed time before alert (10-25 s)", "eye_closed_seconds", "slider", (10, 25)),
                ("Eye-closure threshold (% closed)", "eye_closure_threshold", "pct", (30, 90)),
                ("Head/neck tilt limit (degrees down)", "head_pitch_limit", "int", (20, 80)),
                ("Cooldown after alert (s)", "cooldown_seconds", "int", (1, 120)),
            ]),
            ("Alert", [
                ("Alert text", "alert_text", "str", None),
                ("Overlay peak opacity (%)", "overlay_opacity", "slider", (20, 90)),
                ("Play alert sound", "sound_enabled", "bool", None),
                ("Volume (%)", "volume", "slider", (0, 100)),
                ("Custom sound file (wav/ogg/mp3)", "custom_sound", "file", None),
            ]),
            ("Incident recording", [
                ("Pre-event buffer (s)", "buffer_seconds", "int", (3, 30)),
                ("Recording mode", "record_mode", "choice", ["until_dismiss", "fixed"]),
                ("Post-trigger seconds (fixed mode)", "post_trigger_seconds", "int", (0, 60)),
                ("Maximum incident length (s)", "max_incident_seconds", "int", (10, 600)),
                ("Save desktop screenshot", "save_screenshot", "bool", None),
                ("Save webcam photo", "save_cam_photo", "bool", None),
                ("Save incident video", "save_video", "bool", None),
                ("Incidents folder", "incidents_dir", "dir", None),
                ("Auto-delete after (days, 0 = never)", "retention_days", "int", (0, 3650)),
            ]),
            ("Wellbeing reminders", [
                ("Break reminders (20-20-20)", "break_reminders", "bool", None),
                ("Break interval (minutes)", "break_interval_min", "int", (5, 180)),
                ("Slouch reminders", "slouch_reminders", "bool", None),
                ("Low blink-rate reminder", "low_blink_reminder", "bool", None),
            ]),
            ("Camera && performance", [
                ("Camera index", "camera_index", "int", (0, 9)),
                ("AI inference rate (FPS)", "infer_fps", "int", (5, 30)),
                ("Mirror preview", "mirror_preview", "bool", None),
                ("Show face mesh", "show_mesh", "bool", None),
                ("Show body outline", "show_pose", "bool", None),
            ]),
            ("Schedule && system", [
                ("Only monitor during schedule", "schedule_enabled", "bool", None),
                ("Schedule start", "schedule_start", "time", None),
                ("Schedule end", "schedule_end", "time", None),
                ("Launch at login", "autostart", "bool", None),
                ("Start minimised", "start_minimized", "bool", None),
                ("Close button minimises to tray", "minimize_to_tray", "bool", None),
                ("Start monitoring automatically", "auto_start_monitoring", "bool", None),
                ("Profile name (one per person)", "profile_name", "str", None),
            ]),
        ]
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        top = QHBoxLayout()
        b = QPushButton("Calibrate")
        b.setObjectName("primary")
        b.clicked.connect(self.start_calibration)
        top.addWidget(b)
        b2 = QPushButton("Test alert sound")
        b2.clicked.connect(self.test_sound)
        top.addWidget(b2)
        top.addStretch(1)
        lay.addLayout(top)
        for title, rows in sections:
            box = QGroupBox(title)
            form = QFormLayout(box)
            for label, attr, kind, opts in rows:
                form.addRow(label, self._make_field(attr, kind, opts))
            lay.addWidget(box)

        mem = QGroupBox("Adaptive memory && backups")
        ml = QVBoxLayout(mem)
        self.learned_label = QLabel("")
        self.learned_label.setWordWrap(True)
        ml.addWidget(self.learned_label)
        row = QHBoxLayout()
        for text, fn, name in (("Reset Learned Memory", self.reset_learning, "danger"),
                               ("Backup now", self.backup_now, ""), ("Restore from backup...", self.restore_backup, "")):
            btn = QPushButton(text)
            if name:
                btn.setObjectName(name)
            btn.clicked.connect(fn)
            row.addWidget(btn)
        row.addStretch(1)
        ml.addLayout(row)
        lay.addWidget(mem)
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    def _make_field(self, attr: str, kind: str, opts):
        val = getattr(self.s, attr)
        if kind == "choice":
            w = QComboBox()
            w.addItems(opts)
            w.setCurrentText(str(val))
            w.currentTextChanged.connect(lambda v, a=attr: self._set(a, v))
        elif kind == "slider":
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(*opts)
            sl.setValue(int(val))
            lab = QLabel(str(int(val)))
            lab.setMinimumWidth(30)
            sl.valueChanged.connect(lambda v, a=attr, l=lab: (l.setText(str(v)), self._set(a, v)))
            h.addWidget(sl)
            h.addWidget(lab)
        elif kind in ("int", "pct"):
            w = QSpinBox()
            w.setRange(*opts)
            if kind == "pct":
                w.setSuffix(" %")
                w.setValue(round(val * 100))
                w.valueChanged.connect(lambda v, a=attr: self._set(a, v / 100.0))
            else:
                w.setValue(int(val))
                w.valueChanged.connect(lambda v, a=attr: self._set(a, v))
        elif kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(val))
            w.toggled.connect(lambda v, a=attr: self._set(a, v))
        elif kind == "time":
            w = QTimeEdit(QTime.fromString(str(val), "HH:mm"))
            w.setDisplayFormat("HH:mm")
            w.timeChanged.connect(lambda t, a=attr: self._set(a, t.toString("HH:mm")))
        elif kind in ("str", "dir", "file"):
            edit = QLineEdit(str(val))
            edit.editingFinished.connect(lambda a=attr, e=edit: self._set(a, e.text()))
            if kind == "str":
                w = edit
            else:
                w = QWidget()
                h = QHBoxLayout(w)
                h.setContentsMargins(0, 0, 0, 0)
                btn = QPushButton("Browse...")

                def browse(_=False, a=attr, e=edit, k=kind):
                    path = (QFileDialog.getExistingDirectory(self, "Choose folder") if k == "dir"
                            else QFileDialog.getOpenFileName(self, "Choose file", "", "Audio (*.wav *.ogg *.mp3)")[0])
                    if path:
                        e.setText(path)
                        self._set(a, path)
                btn.clicked.connect(browse)
                h.addWidget(edit, 1)
                h.addWidget(btn)
        return w

    def _set(self, attr: str, value) -> None:
        setattr(self.s, attr, value)
        self.s.clamp()
        self.s.save()
        try:
            if attr == "autostart":
                set_autostart(bool(value))
            elif attr == "buffer_seconds":
                self.ctrl.ring.resize(self.s.buffer_seconds, self.s.capture_fps)
            elif attr in ("volume", "sound_enabled", "custom_sound"):
                self.ctrl.audio.reload()
            elif attr == "profile_name":
                self.ctrl.set_profile(self.memory.load_profile(self.s.profile_name))
                self.update_learned_label()
            elif attr == "camera_index" and self.ctrl.running:
                QTimer.singleShot(900, self._restart_monitoring)   # debounce while typing
        except Exception as exc:
            log.exception("Applying setting %s failed", attr)
            self.statusBar().showMessage(f"Could not apply {attr}: {exc}", 8000)

    def _restart_monitoring(self) -> None:
        if self.ctrl.running:
            self.ctrl.stop()
            self.ctrl.start()

    def test_sound(self) -> None:
        self.ctrl.audio.play()
        QTimer.singleShot(2500, self.ctrl.audio.stop)

    def update_learned_label(self) -> None:
        p = self.ctrl.profile
        cal = f"calibrated {p.calibrated_at}" if p.calibrated else "not calibrated yet"
        self.learned_label.setText(
            f"Profile '{p.name}': {cal}.  Baseline EAR {p.baseline_ear:.3f}, neutral pitch {p.baseline_head_pitch:+.1f}°.\n"
            f"Learned tolerance: eyes +{p.learned_eye_offset * 100:.1f} points, head +{p.learned_pitch_offset:.1f}°  "
            f"({p.false_positive_count} wrong alerts, {p.confirmed_count} confirmed).")

    def reset_learning(self) -> None:
        if QMessageBox.question(self, "Reset Learned Memory",
                                "Clear everything FocusGuard learned from your 'Wrong Alert' feedback?\n"
                                "Your calibration is kept.") == QMessageBox.StandardButton.Yes:
            self.ctrl.reset_learning()
            self.update_learned_label()

    def backup_now(self) -> None:
        path = self.memory.backup_daily(self.s.daily_backup_keep, force=True)
        self.statusBar().showMessage(f"Backup written: {path}", 10000)

    def restore_backup(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Restore backup", str(BACKUP_DIR), "JSON (*.json)")
        if path:
            try:
                n = self.memory.restore_from_backup(Path(path))
                self.ctrl.set_profile(self.memory.load_profile(self.s.profile_name))
                self.update_learned_label()
                self.statusBar().showMessage(f"Restored {n} records", 8000)
            except Exception as exc:
                QMessageBox.warning(self, "Restore failed", str(exc))

    # =================================================================== tray / window
    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(make_icon(), self)
        menu = QMenu()
        menu.addAction("Show FocusGuard", self.show_normal)
        self.act_toggle = QAction("Start monitoring", self)
        self.act_toggle.triggered.connect(self.toggle_monitoring)
        menu.addAction(self.act_toggle)
        menu.addAction("Calibrate", self.start_calibration)
        sn = menu.addMenu("Snooze")
        for mins in (5, 15, 30, 60):
            sn.addAction(f"{mins} min", lambda _c=False, m=mins: self.ctrl.snooze(m))
        menu.addAction("Resume", lambda: (self.ctrl.pause(False), self.ctrl.snooze(0)))
        menu.addSeparator()
        menu.addAction("About", self.show_about)
        menu.addAction("Quit", self.quit_app)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda r: self.show_normal()
                                    if r == QSystemTrayIcon.ActivationReason.DoubleClick else None)
        self.tray.setToolTip(f"{APP_NAME} by {AUTHOR}")
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

    def show_about(self) -> None:
        QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h3>{APP_NAME} v{APP_VERSION}</h3>"
            "<p>AI focus &amp; posture monitor. Everything runs locally on your computer: "
            "no cloud, no uploads.</p>"
            f"<p><b>Created by {AUTHOR}</b><br>{COPYRIGHT_NOTICE}<br>"
            f"Free and open source under the {LICENSE_NAME}. See the LICENSE and NOTICE.md files.</p>"
            "<p>Built with MediaPipe, OpenCV, PySide6 (Qt), mss, pygame and psutil.</p>")

    def show_normal(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_app(self) -> None:
        self._really_quit = True
        self.close()

    def closeEvent(self, e) -> None:
        if (not self._really_quit and self.s.minimize_to_tray and self.tray.isVisible()):
            e.ignore()
            self.hide()
            self.tray.showMessage(APP_NAME, "Still running in the system tray.",
                                  QSystemTrayIcon.MessageIcon.Information, 3000)
            return
        self.ctrl.shutdown()
        try:
            self.memory.backup_daily(self.s.daily_backup_keep)
        except Exception:
            log.exception("Backup on exit failed")
        self.tray.hide()
        e.accept()
        QApplication.quit()
