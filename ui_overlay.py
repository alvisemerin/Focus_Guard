# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Full-screen red alert overlay (one window per monitor, always on top).

The primary monitor shows the message and the two buttons; secondary monitors only show the red pulse
and the message, so the intervention cannot be dodged by looking at another screen.
"""
from __future__ import annotations

import math
from typing import List

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

BTN_BASE = ("QPushButton{font-size:20px;font-weight:700;padding:16px 28px;border-radius:12px;border:2px solid white;}")


class AlertOverlay(QWidget):
    resume_clicked = Signal()
    false_clicked = Signal()

    def __init__(self, screen, show_controls: bool, text: str, detail: str, max_opacity: float):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.max_opacity = max_opacity
        self._t = 0.0

        lay = QVBoxLayout(self)
        lay.addStretch(1)
        title = QLabel(text)
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color:white;font-size:54px;font-weight:900;background:transparent;")
        sub = QLabel(detail)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color:#ffe0e0;font-size:20px;background:transparent;")
        lay.addWidget(title)
        lay.addWidget(sub)
        if show_controls:
            row = QHBoxLayout()
            row.addStretch(1)
            ok = QPushButton("I'm Awake / Resume")
            ok.setStyleSheet(BTN_BASE + "QPushButton{background:#16a34a;color:white;}QPushButton:hover{background:#22c55e;}")
            bad = QPushButton("Wrong Alert (False Positive)")
            bad.setStyleSheet(BTN_BASE + "QPushButton{background:#374151;color:white;}QPushButton:hover{background:#4b5563;}")
            ok.clicked.connect(self.resume_clicked)
            bad.clicked.connect(self.false_clicked)
            row.addWidget(ok)
            row.addSpacing(24)
            row.addWidget(bad)
            row.addStretch(1)
            lay.addSpacing(36)
            lay.addLayout(row)
            ok.setDefault(True)
        lay.addStretch(1)

        self._pulse = QTimer(self, interval=33, timeout=self._tick)
        self._pulse.start()
        self._top = QTimer(self, interval=700, timeout=self._keep_on_top)   # stay above new windows
        self._top.start()

    def _tick(self) -> None:
        self._t += 0.033
        self.update()

    def _keep_on_top(self) -> None:
        self.raise_()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        k = 0.5 + 0.5 * math.sin(2 * math.pi * self._t / 1.1)          # pulse 0..1
        p.fillRect(self.rect(), QColor(215, 0, 0, int(255 * self.max_opacity * (0.45 + 0.55 * k))))
        p.setPen(QPen(QColor(255, 40, 40, int(255 * min(1.0, self.max_opacity + 0.3) * (0.5 + 0.5 * k))), 16))
        p.drawRect(self.rect().adjusted(8, 8, -8, -8))

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.resume_clicked.emit()


class OverlayManager(QObject):
    resume = Signal()
    false_positive = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._windows: List[AlertOverlay] = []

    @property
    def visible(self) -> bool:
        return bool(self._windows)

    def show_alert(self, text: str, detail: str, opacity_percent: int) -> None:
        self.hide_alert()
        primary = QGuiApplication.primaryScreen()
        for scr in QGuiApplication.screens():
            w = AlertOverlay(scr, scr == primary, text, detail, opacity_percent / 100.0)
            w.resume_clicked.connect(self.resume)
            w.false_clicked.connect(self.false_positive)
            w.showFullScreen()
            w.raise_()
            if scr == primary:
                w.activateWindow()
                w.setFocus()
            self._windows.append(w)

    def hide_alert(self) -> None:
        for w in self._windows:
            w.close()
            w.deleteLater()
        self._windows = []
