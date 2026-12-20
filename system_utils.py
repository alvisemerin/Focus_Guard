# FocusGuard - AI Focus & Posture Monitor
# Copyright (c) 2026 Alvis Emerin Jobi
# Licensed under the MIT License (see the LICENSE file). SPDX-License-Identifier: MIT
"""Hardware detection, CPU/GPU telemetry, launch-at-login, incident retention."""
from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from config import BASE_DIR

log = logging.getLogger("focusguard.system")

try:
    import psutil
except ImportError:            # telemetry is optional
    psutil = None


def detect_hardware() -> dict:
    """CPU / GPU summary plus which ONNX Runtime accelerators exist (CUDA, DirectML)."""
    info = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count() or 1,
            "ram_gb": None, "gpu": None, "providers": []}
    if psutil:
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    try:
        import pynvml
        pynvml.nvmlInit()
        name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
        info["gpu"] = name.decode() if isinstance(name, bytes) else name
    except Exception:
        pass
    try:
        import onnxruntime as ort
        info["providers"] = ort.get_available_providers()
    except Exception:
        pass
    return info


def describe_compute(info: Optional[dict] = None) -> str:
    info = info or detect_hardware()
    accel = [p.replace("ExecutionProvider", "") for p in info["providers"]
             if p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider")]
    gpu = info["gpu"] or "no NVIDIA GPU detected"
    return (f"CPU: {info['cores']} cores | GPU: {gpu} | ONNX accelerators: "
            f"{', '.join(accel) if accel else 'none (CPU fallback)'}")


class ResourceMonitor:
    """CPU / RAM of this process, plus overall GPU utilisation when NVIDIA NVML is available."""

    def __init__(self) -> None:
        self.proc = psutil.Process() if psutil else None
        self.ncpu = (psutil.cpu_count() or 1) if psutil else 1
        self._nvml = None
        self._handle = None
        if self.proc:
            self.proc.cpu_percent(None)
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass

    def sample(self) -> dict:
        out = {"cpu": None, "mem_mb": None, "gpu": None}
        if self.proc:
            out["cpu"] = self.proc.cpu_percent(None) / self.ncpu
            out["mem_mb"] = self.proc.memory_info().rss / 2 ** 20
        if self._nvml:
            try:
                out["gpu"] = float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
            except Exception:
                pass
        return out

    def text(self) -> str:
        s = self.sample()
        cpu = f"{s['cpu']:.0f}%" if s["cpu"] is not None else "n/a"
        gpu = f"{s['gpu']:.0f}%" if s["gpu"] is not None else "n/a"
        mem = f"{s['mem_mb']:.0f} MB" if s["mem_mb"] is not None else "n/a"
        return f"CPU {cpu}  |  GPU {gpu}  |  RAM {mem}"


def set_autostart(enabled: bool) -> None:
    """Launch FocusGuard (minimised) at login on Windows, macOS and Linux."""
    exe, main = sys.executable, str(BASE_DIR / "main.py")
    if sys.platform.startswith("win"):
        import winreg
        pw = Path(exe).with_name("pythonw.exe")
        exe = str(pw) if pw.exists() else exe
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                             0, winreg.KEY_SET_VALUE)
        try:
            if enabled:
                winreg.SetValueEx(key, "FocusGuard", 0, winreg.REG_SZ, f'"{exe}" "{main}" --minimized')
            else:
                try:
                    winreg.DeleteValue(key, "FocusGuard")
                except FileNotFoundError:
                    pass
        finally:
            winreg.CloseKey(key)
    elif sys.platform == "darwin":
        plist = Path.home() / "Library/LaunchAgents/com.focusguard.app.plist"
        if enabled:
            plist.parent.mkdir(parents=True, exist_ok=True)
            plist.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict>'
                '<key>Label</key><string>com.focusguard.app</string><key>RunAtLoad</key><true/>'
                f'<key>ProgramArguments</key><array><string>{exe}</string><string>{main}</string>'
                '<string>--minimized</string></array></dict></plist>\n', "utf-8")
        else:
            plist.unlink(missing_ok=True)
    else:
        desktop = Path.home() / ".config/autostart/focusguard.desktop"
        if enabled:
            desktop.parent.mkdir(parents=True, exist_ok=True)
            desktop.write_text("[Desktop Entry]\nType=Application\nName=FocusGuard\n"
                               f'Exec="{exe}" "{main}" --minimized\nX-GNOME-Autostart-enabled=true\n', "utf-8")
        else:
            desktop.unlink(missing_ok=True)


def cleanup_old_incidents(root: str, days: int) -> int:
    """Delete incident day-folders (YYYY-MM-DD) older than `days`. 0 = keep forever. Touches nothing else."""
    if days <= 0:
        return 0
    base, removed = Path(root), 0
    if not base.is_dir():
        return 0
    cutoff = datetime.now() - timedelta(days=days)
    for d in base.iterdir():
        try:
            if d.is_dir() and datetime.strptime(d.name, "%Y-%m-%d") < cutoff:
                shutil.rmtree(d)
                removed += 1
        except (ValueError, OSError):
            continue
    return removed
