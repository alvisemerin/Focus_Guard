# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Alert sound. Generates a siren WAV on first run (no assets to ship), plays it in a loop.

Backends tried in order: pygame.mixer (volume control) -> winsound on Windows (no volume control).
"""
from __future__ import annotations

import logging
import math
import struct
import sys
import wave
from pathlib import Path

from config import DATA_DIR, Settings

log = logging.getLogger("focusguard.audio")
SIREN_PATH = DATA_DIR / "siren.wav"


def generate_siren(path: Path, seconds: float = 2.0, rate: int = 22050) -> None:
    """Rising/falling 600-1200 Hz siren, mono 16-bit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * rate)
    phase = 0.0
    frames = bytearray()
    for i in range(n):
        t = i / rate
        freq = 900 + 300 * math.sin(2 * math.pi * t / seconds)
        phase += 2 * math.pi * freq / rate
        frames += struct.pack("<h", int(0.7 * 32767 * math.sin(phase)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


class AlertSound:
    def __init__(self, settings: Settings):
        self.s = settings
        self._pygame = None
        self._sound = None
        self._playing = False
        self.reload()

    def _path(self) -> Path:
        custom = Path(self.s.custom_sound) if self.s.custom_sound else None
        if custom and custom.is_file():
            return custom
        if not SIREN_PATH.exists():
            generate_siren(SIREN_PATH)
        return SIREN_PATH

    def reload(self) -> None:
        """(Re)load the sound file and apply the volume."""
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._pygame = pygame
            self._sound = pygame.mixer.Sound(str(self._path()))
            self._sound.set_volume(self.s.volume / 100.0)
        except Exception as exc:
            log.warning("pygame audio unavailable (%s); falling back where possible", exc)
            self._pygame = self._sound = None

    def play(self) -> None:
        if not self.s.sound_enabled or self.s.volume <= 0:
            return
        self.reload()                       # picks up volume / custom file changes
        if self._sound is not None:
            self._sound.play(loops=-1)
            self._playing = True
        elif sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(str(self._path()), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
            self._playing = True

    def stop(self) -> None:
        if not self._playing:
            return
        self._playing = False
        try:
            if self._sound is not None:
                self._sound.stop()
            elif sys.platform.startswith("win"):
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            log.exception("Could not stop alert sound")
