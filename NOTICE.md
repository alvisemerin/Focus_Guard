# Notice

**FocusGuard** - Copyright (c) 2026 **Alvis Emerin Jobi**. Free and open-source software released under the
[MIT License](LICENSE). Keep the copyright notice and the LICENSE file when you copy, modify or redistribute it.

## Third-party software (installed separately, each under its own licence)
| Package | Licence | Used for |
|---|---|---|
| MediaPipe | Apache-2.0 | Face mesh and pose landmarks |
| OpenCV (opencv-contrib-python) | Apache-2.0 | Camera capture, drawing, video writing |
| PySide6 (Qt for Python) | LGPL-3.0 / GPL / commercial | User interface (LGPL keeps this project free to stay MIT) |
| NumPy | BSD-3-Clause | Maths |
| mss | MIT | Screenshots |
| pygame | LGPL-2.1 | Alert sound |
| psutil | BSD-3-Clause | CPU / RAM telemetry |
| nvidia-ml-py (optional) | BSD-3-Clause | GPU telemetry |

These packages are downloaded by pip at install time and are not copied into this repository. If you bundle them into an
installer, follow their licence terms (for example, ship the LGPL notices for PySide6/Qt and pygame).

## Disclaimer
FocusGuard is a productivity aid, not a medical or safety device. Do not rely on it for driving, operating machinery
or any situation where drowsiness is dangerous. This notice is not legal advice.
