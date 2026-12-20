# Changelog

## 1.1.1
**Fixed: no camera preview / nothing works with newer MediaPipe**
- MediaPipe 0.10.22+ removed `mp.solutions`, which crashed the AI thread on start (`module 'mediapipe' has no
  attribute 'solutions'`), so no frame ever reached the preview. `vision_engine.py` now has two interchangeable
  backends and picks the right one automatically: the legacy solutions API, or the new Tasks API
  (FaceLandmarker + PoseLandmarker, models downloaded once into `data/models/`).
- Clear, actionable error if a model file cannot be downloaded (shows the URL and the folder to put the file in).
- The preview now shows what is happening ("Starting camera...", model download progress, "Cannot open camera N"
  with a checklist) instead of staying black; a frozen last frame is cleared when the camera disconnects.
- `--check` reports the MediaPipe API in use and warns about conflicting OpenCV packages and unsupported setups.
- Eye-openness percentage labels no longer overlap on small faces.
- Python 3.13+ is only rejected when MediaPipe itself is missing.
- New tests: `tests/test_backends.py`.
