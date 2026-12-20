# FocusGuard: AI Focus & Posture Monitor

**Created by Alvis Emerin Jobi** | Copyright (c) 2026 Alvis Emerin Jobi | Free and open source under the [MIT License](LICENSE)

FocusGuard watches your webcam while you work or study. If your **eyes stay closed too long** (drowsiness) or your
**head drops forward**, it interrupts you with a full-screen pulsing red alert and a siren, and it automatically saves
evidence: a screenshot, a webcam photo and a video that includes the **10 seconds before** the alert. It learns from your
"Wrong Alert" clicks to become more accurate for you. **Everything runs locally. Nothing is uploaded.**

> **About the screenshots:** they are generated from the real FocusGuard interface. The camera picture is a drawn
> illustration, because the images were produced without a webcam. On your computer the preview shows your own face.

## Contents
1. [Install](#1-install-5-minutes) | 2. [First run](#2-first-run-step-by-step) | 3. [How it works](#3-how-it-works)
4. [The screens, explained](#4-the-screens-explained) | 5. [Settings reference](#5-settings-reference)
6. [Where your files go](#6-where-your-files-go) | 7. [Extra features](#7-extra-features) | 8. [GPU and speed](#8-gpu-and-speed)
9. [Troubleshooting](#9-troubleshooting) | 10. [Privacy, license, contributing](#10-privacy-license-contributing)

---

## 1. Install (5 minutes)
![Install in 3 steps](docs/images/00_quick_install.png)

You need: a computer with a webcam, an internet connection (about 400 MB download, one time) and about 1.5 GB free disk space.
**You do not need to install Python.** The installer downloads its own private Python 3.12 into the project folder and never
touches your system Python. That also fixes errors like *"No matching distribution found for mediapipe"* on newer Python versions.

### Linux (Ubuntu, Debian, Mint, Fedora, Arch, openSUSE and relatives)
1. Unzip `focusguard.zip` and open a terminal in the `focusguard` folder
   (file manager: right-click the folder, "Open in Terminal"). Or: `cd ~/Downloads/focusguard`
2. Run the installer. It asks for your password once, to install the small system libraries that the window system needs:
   ```bash
   chmod +x install.sh run.sh
   ./install.sh
   ```
3. Wait until you see **`Done!  Start FocusGuard with:   ./run.sh`**
4. Start the app: `./run.sh` (or search for **FocusGuard** in your application menu).

### macOS (11 or newer, Apple Silicon recommended)
1. Unzip and open **Terminal** in the `focusguard` folder (`cd ~/Downloads/focusguard`).
2. `chmod +x install.sh run.sh && ./install.sh`
3. Start with `./run.sh`. When macOS asks, allow **Camera** (and **Screen Recording**, which is needed for the incident
   screenshot): *System Settings > Privacy & Security*. Restart the app after allowing.

### Windows 10 / 11 (64-bit)
1. Right-click `focusguard.zip` > **Extract All...**, then open the extracted `focusguard` folder.
2. Double-click **`install.bat`** and wait until it says **Done!** (if Windows SmartScreen warns, choose *More info > Run anyway*).
3. Double-click **`run.bat`** to start FocusGuard. Allow camera access if Windows asks
   (*Settings > Privacy & security > Camera > Let desktop apps access your camera*).

### Check that everything works
`./run.sh --check` (Windows: `run.bat --check`) prints your Python version, which packages are present and which camera
indexes work. `./run.sh --version` shows the version, author and license.

### Other ways to install, update, uninstall
* Manual install with venv or Conda, every distribution's package list, permissions and a troubleshooting table are in
  **[INSTALL.md](INSTALL.md)**.
* **Update:** replace the source files with the new version and run the installer again. Your `data/` folder (settings, learned memory) is kept.
* **Uninstall:** turn off *Launch at login* in Settings, then delete the `focusguard` folder.

---

## 2. First run, step by step
1. Start FocusGuard. You see the **Monitor** tab (picture below).
2. Click **Start Monitoring**. The camera turns on and the green outlines appear on your face and shoulders.
3. Click **Calibrate**, read the message, press OK, then **sit as you normally work and look at the screen for about 2 seconds**.
   FocusGuard measures your open-eye size, neutral head angle and neck posture. All percentages and degrees are relative to *you*.
4. (Optional) Click **Test Alert** to see and hear the alert once, so you know what to expect.
5. Work as usual. You can close the window: FocusGuard keeps running in the **system tray** (use the tray icon to show, pause or quit).

![Monitor tab with arrows](docs/images/01_monitor_focused_annotated.png)

Tips for good accuracy: face a window or lamp (avoid strong light behind you), keep the camera at eye level, make sure your
shoulders are in view, and **calibrate again whenever you move the camera or change your chair**.

---

## 3. How it works
![How FocusGuard works](docs/images/00_how_it_works.png)

**The pipeline**
1. **Capture thread** reads the webcam at about 30 FPS and keeps the last **10 seconds** of frames in memory (compressed, about 12 MB).
2. **AI inference thread** runs MediaPipe **FaceMesh** (478 face points) and **Pose** (shoulders and nose) about 15 times per second.
3. From those points it computes three numbers: **eye openness**, **head pitch** and **neck posture**.
4. The **alert engine** applies the rules below and decides when to alert.
5. On an alert: the **screenshot is taken first** (before the red screen appears), then the overlay and siren start, and the **recorder thread** writes the files without slowing the camera.
6. Your button press feeds the **adaptive memory**, which slightly adjusts the thresholds for you.

**Eye drowsiness rule**
* Eye openness uses the *Eye Aspect Ratio* (EAR: eyelid gap divided by eye width), shown as a percentage of **your** calibrated open eye.
* "Closed" means **more than 50 % closed**. If that lasts **15 seconds** in a row (adjustable 10-25 s), the alert fires.
* Blinks, squints and quick glances are filtered out (median filter plus a short "eyes really open again" delay), and the timer resets as soon as your eyes are open.

**Head and neck rule**
* A 3D head-pose estimate gives your head pitch. If your head bends **45° or more downward** compared with your calibrated neutral pose, the alert fires almost immediately (after about 0.4 s, to ignore jitter).
* If your face disappears while your body is still visible and your head has dropped below the shoulder line (a deep nod), that also counts.
* After you dismiss an alert there is a **5-second cooldown** so it cannot loop.

**Status values:** `FOCUSED` (all fine) | `WARNING` (alert on screen) | `COOLDOWN` (grace period) | `PAUSED` (paused, snoozed or outside your schedule) | `AWAY` (nobody in view, timers paused) | `CALIBRATING`.

**Learning from you**
* **I'm Awake / Resume** = the alert was right. It slowly relaxes any extra tolerance back toward the default.
* **Wrong Alert** = the alert was a mistake. FocusGuard raises the matching tolerance a small step (+1.5 points for eyes, +1° for head, capped at +15 points / +15°) and remembers the hour of day, so repeated mistakes at the same hour add a little more tolerance there.
* Everything is stored in `data/focusguard_memory.db` with a **daily JSON backup**. *Reset Learned Memory* in Settings clears it while keeping your calibration.

---

## 4. The screens, explained

### Monitor: eyes closed, alert about to fire
![Eyes closed state](docs/images/02_monitor_eyes_closed_annotated.png)

### The alert screen
It covers **every monitor**, stays on top, pulses red and plays a siren. Press **Enter** or click a button.

![Alert overlay with arrows](docs/images/03_alert_overlay_annotated.png)

### History & Insights
![History with arrows](docs/images/04_history_annotated.png)

### Settings (everything is saved automatically)
![Settings with arrows](docs/images/05_settings_annotated.png)

Plain (un-annotated) versions of every screenshot are in [`docs/images`](docs/images).

---

## 5. Settings reference
| Setting | Default | Meaning |
|---|---|---|
| Sensitivity | Medium | Low / Medium / High: how strongly blinks and jitter are filtered |
| Eyes-closed time before alert | 15 s | 10-25 s |
| Eye-closure threshold | 50 % | What counts as "closed" |
| Head/neck tilt limit | 45° | Downward tilt from your neutral pose |
| Cooldown after alert | 5 s | Grace period after you dismiss |
| Alert text, opacity, sound, volume | spec text, 60 %, on, 80 % | Look and sound of the alert; you can pick your own sound file |
| Pre-event buffer | 10 s | Video kept from before the alert |
| Recording mode | until_dismiss | Record until you dismiss, or a fixed number of seconds |
| Save screenshot / photo / video | all on | Turn off any capture for privacy |
| Auto-delete after | 30 days | Old incident folders are removed (0 = keep forever) |
| Break / slouch / blink reminders | on | Gentle tray notifications, no red screen |
| Camera index, AI inference rate | 0, 15 FPS | Pick another camera; lower FPS to use less CPU |
| Schedule | off | Only monitor between two times (overnight ranges work) |
| Launch at login, start minimised, tray | off, off, on | Run quietly in the background |
| Profile name | default | One profile per person on a shared computer |

## 6. Where your files go
```
focusguard/
  incidents/2026-12-20/                      <- created automatically
      20261220_101628_screen.png             desktop screenshot at the moment of the alert
      20261220_101628_cam.jpg                webcam photo
      20261220_101628_incident.mp4           10 s before + live until dismissed
      20261220_101628_event.json             reason and measurements
  data/
      settings.json                          your settings
      focusguard_memory.db                   adaptive memory (SQLite)
      backups/focusguard_backup_YYYY-MM-DD.json
      logs/focusguard.log
```
Open any alert's folder by double-clicking its row in **History & Insights**.

## 7. Extra features
System-tray mode with pause and snooze | break reminders (20-20-20 rule) | slouch and low-blink reminders | 7-day history chart,
focus score and CSV export | backup and restore | multiple profiles | monitoring schedule | launch at login (Windows/macOS/Linux) |
automatic cleanup of old incidents | per-capture privacy switches | custom alert sound | camera auto-reconnect |
low-light warning | single-instance protection | installation self-check (`--check`) | rotating log file | unit tests.

## 8. GPU and speed
* MediaPipe's desktop Python API runs on the **CPU**, which is fast enough for real time (about 15-30 AI frames per second on an ordinary laptop). FocusGuard works without any GPU.
* The Monitor tab shows your detected hardware and live NVIDIA GPU use (`pip install nvidia-ml-py` inside the `.venv` to enable it).
* The AI code lives in `vision_engine.py`, so an ONNX/PyTorch model with CUDA or DirectML can be added by changing that one file.
* Too much CPU use? Lower **AI inference rate** to 10 in Settings.

## 9. Troubleshooting
| Problem | Fix |
|---|---|
| `No matching distribution found for mediapipe` | Use `./install.sh` / `install.bat` (they use Python 3.12) |
| Empty preview / "Monitoring stopped" / `mediapipe has no attribute solutions` | Newer MediaPipe detected: v1.1.1 supports it (one-time model download), or install the pinned version: `pip install "mediapipe==0.10.21" "numpy<2"`. Run `./run.sh --check` to see which one you have |
| `ModuleNotFoundError` | Start with `./run.sh` or `run.bat`, not plain `python main.py` |
| Camera not found | Close other apps using it, try **Camera index** 1, check permissions, run `--check` |
| Qt "xcb" plugin error on Linux | Re-run `./install.sh`; Wayland-only systems: `QT_QPA_PLATFORM=xcb ./run.sh` |
| Black screenshots on Linux | Wayland blocks screen capture; log in with an X11 session |
| Shoulders not detected | MediaPipe downloads a small model once; connect to the internet and restart |
| Alert shows behind a game | Use borderless-window mode; exclusive fullscreen can cover any overlay |

More in **[INSTALL.md](INSTALL.md)**. FocusGuard is a productivity aid, not a medical or safety device; do not rely on it when drowsiness is dangerous (for example while driving).

## 10. Privacy, license, contributing
* **Privacy:** the app has no cloud features. Video, screenshots, memory and recordings stay on your computer. (The only network use is the installer, and MediaPipe's one-time download of its small pose/face model files.)
* **License:** [MIT](LICENSE), Copyright (c) 2026 **Alvis Emerin Jobi**. You may use, modify and share it, including commercially, if you keep the copyright notice and license text. Third-party libraries keep their own licenses: see [NOTICE.md](NOTICE.md). The interface uses PySide6 (LGPL) so the project can stay MIT.
* **Contributing:** pull requests are welcome. Contributors keep their copyright and agree to release their changes under the same MIT license. Run the tests with `.venv/bin/python -m pytest -q tests` (install pytest first: `uv pip install --python .venv/bin/python pytest`).

### Project layout
`main.py` entry | `config.py` settings, profile, author info | `vision_engine.py` EAR + head pose + drawing | `calibration.py` |
`alert_engine.py` rules and reminders | `adaptive_memory.py` SQLite, learning, backups | `recorder.py` ring buffer + writer |
`audio.py` | `workers.py` threads + controller | `ui_overlay.py` red alert | `ui_dashboard.py` window and tray |
`system_utils.py` | `install.sh` / `install.bat` / `run.sh` / `run.bat` | `docs/` screenshots | `tests/`
