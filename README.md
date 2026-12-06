# Polaroid Face Cam (OpenCV)

A beginner-friendly real-time Python + OpenCV project that detects your face from the webcam and overlays a classic Polaroid-style white frame with a soft drop shadow that scales and follows your face smoothly.

## Features

- **Real-time face detection** using OpenCV's built-in YuNet detector (`cv2.FaceDetectorYN`).
- **Smooth tracking** via an Exponential Moving Average (`SmoothBoxTracker`) to eliminate bounding-box jitter and brief flicker.
- **Responsive Polaroid proportions** that resize automatically as you move closer to or farther from the camera.
- **Soft drop shadow** rendered in a tight Region of Interest (ROI) around the card so the face inside remains bright and frame rates stay high.

## Project Structure

- `main.py` — Webcam capture loop, keyboard controls, and display window.
- `face_detector.py` — `FaceDetector` wrapper around OpenCV's YuNet ONNX model (auto-downloads the model if missing).
- `polaroid.py` — `SmoothBoxTracker`, Polaroid geometry helper, and drop-shadow + white border renderer.
- `models/` — Stores `face_detection_yunet_2023mar.onnx`.
- `requirements.txt` — Python dependencies.

## Setup & Run

1. Install dependencies (already satisfied if `opencv-python` and `numpy` are installed):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the app:

   ```bash
   python3 main.py
   ```

   *(On macOS, grant Camera access to your Terminal or IDE if prompted.)*

## Controls

| Key | Action |
| --- | --- |
| `q` or `Esc` | Quit |
| `s` | Save a Polaroid snapshot to `snapshots/` |
| `m` | Toggle mirror flip |
| `d` | Toggle debug overlay (FPS + raw detection box) |

## Customization

Edit the constants at the top of `main.py`:
- `POSITION_SMOOTHING` / `SIZE_SMOOTHING`: Lower values (`0.1`–`0.2`) give smoother motion; higher values (`0.4`–`0.7`) respond faster.
- `POLAROID_CAPTION`: Set a string like `"SMILE!"` to print centered text on the bottom white border.
