# FocusGuard installation guide

FocusGuard - Copyright (c) 2026 **Alvis Emerin Jobi** - free and open source (MIT License)

## The easy way (all systems)
The installer downloads a private **Python 3.12** and every package into the project's `.venv` folder. It does **not**
change your system Python, so it works even if your Python is too new (3.13+) or too old. You need an internet
connection and about 1.5 GB of free disk space.

| System | Install (one time) | Start |
|---|---|---|
| **Linux** | `cd focusguard && chmod +x install.sh run.sh && ./install.sh` | `./run.sh` (or "FocusGuard" in your app menu) |
| **macOS** | `cd focusguard && chmod +x install.sh run.sh && ./install.sh` | `./run.sh` |
| **Windows 10/11** | double-click `install.bat` | double-click `run.bat` |

Then: **Start Monitoring**, then **Calibrate** (sit naturally, look at the screen, about 2 seconds).
Check everything is fine at any time with `./run.sh --check` (Windows: `run.bat --check`).

## Supported systems
| System | Notes |
|---|---|
| Ubuntu 20.04+ / Debian 11+ / Linux Mint / Pop!_OS / Zorin / elementary / Kali / Raspberry Pi OS 64-bit | Fully scripted (`apt`) |
| Fedora 36+ / RHEL, Rocky, AlmaLinux 8+ / CentOS Stream | Fully scripted (`dnf`/`yum`) |
| Arch / Manjaro / EndeavourOS / Garuda | Fully scripted (`pacman`) |
| openSUSE Leap / Tumbleweed | Fully scripted (`zypper`) |
| NixOS, Alpine (musl), other unusual distros | Not scripted; see "Special cases" below |
| Windows 10 / 11, 64-bit (Intel/AMD) | `install.bat`. If a DLL error appears, install the Microsoft Visual C++ Redistributable (x64) |
| macOS 11 or newer, Apple Silicon (M1-M4) recommended; Intel Macs depend on MediaPipe wheel availability | `install.sh` |
| 64-bit ARM Linux (Raspberry Pi 4/5, ARM laptops) | Works when MediaPipe publishes a wheel for your platform; slower |

32-bit operating systems are not supported.

## What the Linux installer installs
Qt needs a few system libraries to draw windows. The script installs them with your package manager (asks for `sudo`):

* **Debian family:** `libgl1 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libdbus-1-3 libfontconfig1 libasound2`
  (older Ubuntu/Debian without `libgl1`: `sudo apt install libgl1-mesa-glx`)
* **Fedora/RHEL:** `mesa-libGL mesa-libEGL glib2 libSM libXext libXrender libxkbcommon-x11 xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil xcb-util-wm dbus-libs fontconfig alsa-lib`
* **Arch:** `mesa glib2 libsm libxext libxrender libxkbcommon-x11 xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil xcb-util-wm dbus fontconfig alsa-lib`
* **openSUSE:** `Mesa-libGL1 Mesa-libEGL1 libglib-2_0-0 libSM6 libXext6 libXrender1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libdbus-1-3 fontconfig libasound2`

## Manual install (if you prefer not to use the scripts)
You need **Python 3.10, 3.11 or 3.12**. Python 3.13+ will NOT work, because MediaPipe has no wheels for it.

**Option A - Python venv**
```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
**Option B - Conda** (this is what fixes the "No matching distribution found for mediapipe" error on Python 3.13)
```bash
conda create -n focusguard python=3.12 -y
conda activate focusguard
pip install -r requirements.txt
python main.py
```
Getting Python 3.12: Ubuntu `sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt install python3.12 python3.12-venv`;
Fedora `sudo dnf install python3.12`; Arch use `uv`/pyenv/conda; Windows/macOS use python.org or `uv`.

## Permissions
* **Linux:** the camera needs your user in the `video` group if it fails: `sudo usermod -aG video $USER`, then log out and in.
* **macOS:** allow **Camera** and **Screen Recording** for Terminal (or your Python app) in *System Settings > Privacy & Security*.
  Restart the app after granting.
* **Windows:** *Settings > Privacy & security > Camera*: allow desktop apps to use the camera.

## Troubleshooting
| Problem | Fix |
|---|---|
| `No matching distribution found for mediapipe` / `numpy` builds from source | Your Python is 3.13+. Use `./install.sh` / `install.bat`, or Conda option B above |
| **No camera preview, window says "Monitoring stopped", log shows `module 'mediapipe' has no attribute 'solutions'`** | You installed a newer MediaPipe (0.10.22+) that removed the old API. v1.1.1 handles this automatically (it downloads two small model files into `data/models` on first start). For the fully offline setup: `pip install --force-reinstall "mediapipe==0.10.21" "numpy<2"` |
| "The AI model ... could not be downloaded" | Connect to the internet once and start again, or download the file from the URL shown in the message and save it into `data/models/` |
| `import cv2` crashes / Qt window will not open after installing OpenCV | Several OpenCV packages overwrite each other. `pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless` then `pip install opencv-contrib-python`. `python main.py --check` tells you if this is the case |
| `ModuleNotFoundError: No module named 'PySide6'` | Packages are not installed in the Python you are running. Use `./run.sh` / `run.bat` (they use `.venv`) |
| `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"` | Install `libxcb-cursor0` and the xcb libraries above, then run again. Wayland-only: `QT_QPA_PLATFORM=xcb ./run.sh` |
| Camera does not open | Close other apps using the camera, try **Camera index** 1 in Settings, check the permissions above, run `--check` |
| No tray icon on GNOME | Install the "AppIndicator and KStatusNotifierItem Support" extension. The window still works |
| Black or missing screenshots on Linux | Wayland blocks screen capture. Log in with an **X11** session |
| No sound | Check `--check` output and your audio device; pick a custom sound in Settings; on Linux install `libasound2` |
| Pose / shoulders not detected, log says "Pose model unavailable" | MediaPipe downloads its small pose model once. Connect to the internet once and restart |
| High CPU use | Lower **AI inference rate** to 10 in Settings |
| Overlay hidden behind a fullscreen game | Use borderless-window mode; exclusive fullscreen can cover any overlay |

## Special cases
* **NixOS:** `nix-shell -p uv` then `./install.sh`, or use `distrobox` with Ubuntu (below).
* **Alpine / musl, or any distro that fails:** use a Debian/Ubuntu container with `distrobox`:
  `distrobox create -n focus -i ubuntu:24.04 && distrobox enter focus`, then `./install.sh` inside. The camera and screen work through distrobox on X11.
* **Offline / air-gapped machine:** run the installer once on a connected machine of the same OS, then copy the whole folder (including `.venv`).

## Updating, removing
* **Update:** replace the source files with the new version, run the installer again (it keeps your `data/` settings and memory).
* **Uninstall:** turn off *Launch at login* in Settings, delete the `focusguard` folder (and `~/.local/share/applications/focusguard.desktop` on Linux).
  Your settings, learned memory and incidents live in `focusguard/data` and `focusguard/incidents`.
