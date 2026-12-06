"""
main.py
-------
Real-time Webcam Polaroid Face Frame App using OpenCV.

How it works:
1. Captures frames from your webcam in real time.
2. Detects the primary face using OpenCV's YuNet detector (`FaceDetector`).
3. Smooths the face position and size across frames (`SmoothBoxTracker`)
   so the frame glides naturally without jitter.
4. Overlays a Polaroid-style white frame with a wider bottom chin and a soft
   drop shadow around the face (`overlay_polaroid_frame`).

Controls while the window is open:
- Press `q` or `Esc` to quit.
- Press `s` to save a snapshot to the `snapshots/` folder.
- Press `m` to toggle mirror mode (horizontal flip).
- Press `d` to toggle debug info (FPS and raw detection box).
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2

from face_detector import FaceDetector
from polaroid import SmoothBoxTracker, overlay_polaroid_frame

# --- Easy-to-tweak configuration --------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_TITLE = "Polaroid Face Cam"

# Smoothing factors (0.0 = very slow/smooth, 1.0 = instant/no smoothing)
POSITION_SMOOTHING = 0.25
SIZE_SMOOTHING = 0.15

# Optional text on the bottom Polaroid border (e.g., "SMILE!" or leave "")
POLAROID_CAPTION = ""
SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
# ---------------------------------------------------------------------------


def main() -> None:
    # 1. Open the default webcam
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {CAMERA_INDEX}). "
            "Make sure a camera is connected and camera permissions are enabled."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # 2. Initialize the face detector and smooth tracker
    detector = FaceDetector(score_threshold=0.75)
    tracker = SmoothBoxTracker(
        position_alpha=POSITION_SMOOTHING,
        size_alpha=SIZE_SMOOTHING,
        max_missed_frames=10,
    )

    mirror_mode = True
    show_debug = False
    prev_time = time.perf_counter()

    print("Polaroid Face Cam started! Press 'q' or 'Esc' to quit, 's' to save a photo.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam. Exiting...")
                break

            # Mirror horizontally so moving left/right feels natural like a mirror
            if mirror_mode:
                frame = cv2.flip(frame, 1)

            # 3. Detect the largest face and smooth its position/size over time
            raw_face = detector.detect_primary_face(frame)
            smooth_face = tracker.update(raw_face)

            # 4. Draw the Polaroid frame + drop shadow around the smoothed face
            if smooth_face is not None:
                overlay_polaroid_frame(
                    frame,
                    smooth_face,
                    caption=POLAROID_CAPTION,
                )

            # Calculate live FPS for optional debug display
            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - prev_time)
            prev_time = now

            if show_debug:
                if raw_face is not None:
                    rx, ry, rw, rh = raw_face
                    cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 1)
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # Subtle help bar in the top-left corner
            cv2.putText(
                frame,
                "[Q] Quit  [S] Save  [M] Mirror  [D] Debug",
                (16, frame.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_TITLE, frame)

            # 5. Handle keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or Esc
                break
            elif key == ord("m"):
                mirror_mode = not mirror_mode
            elif key == ord("d"):
                show_debug = not show_debug
            elif key == ord("s"):
                SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = SNAPSHOT_DIR / f"polaroid_{timestamp}.png"
                cv2.imwrite(str(out_path), frame)
                print(f"Saved snapshot to {out_path}")
    finally:
        # Always release the webcam and close OpenCV windows cleanly
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
