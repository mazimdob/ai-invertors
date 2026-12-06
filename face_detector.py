"""
face_detector.py
----------------
A beginner-friendly wrapper around OpenCV's built-in YuNet face detector
(`cv2.FaceDetectorYN`).

Why YuNet?
- Included in modern OpenCV (including OpenCV 4.8+ and OpenCV 5.x).
- Much more accurate and resilient to head tilts and lighting than older
  Haar cascades.
- Fast enough for real-time webcam video on CPU.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Type alias for a face bounding box: (x, y, width, height) in pixels
BoundingBox = Tuple[int, int, int, int]

# Official OpenCV Zoo download URL for the lightweight YuNet ONNX model (~227 KB)
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"


def ensure_model_exists(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """
    Make sure the YuNet ONNX model file exists locally.
    If it is missing, download it automatically from the official OpenCV Zoo repo.
    """
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet face detection model to {model_path}...")
    urllib.request.urlretrieve(YUNET_MODEL_URL, model_path)
    print("Download complete.")
    return model_path


class FaceDetector:
    """Real-time face detector powered by OpenCV's FaceDetectorYN (YuNet)."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        detect_max_width: int = 480,
    ) -> None:
        """
        Initialize the face detector.

        Args:
            model_path: Path to the YuNet `.onnx` model file.
            score_threshold: Minimum confidence (0.0 to 1.0) to accept a face.
            nms_threshold: Overlap threshold for merging duplicate detections.
            detect_max_width: Downscale frames wider than this before running
                detection to keep webcam FPS high (coordinates are scaled back).
        """
        resolved_path = ensure_model_exists(Path(model_path))
        self.detect_max_width = detect_max_width
        self._input_size: Tuple[int, int] = (320, 240)

        self._detector = cv2.FaceDetectorYN.create(
            model=str(resolved_path),
            config="",
            input_size=self._input_size,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=5000,
        )

    def detect_primary_face(self, frame: np.ndarray) -> Optional[BoundingBox]:
        """
        Detect faces in `frame` and return the largest face as `(x, y, w, h)`.

        Returns `None` if no face is detected.
        """
        if frame is None or frame.size == 0:
            return None

        frame_h, frame_w = frame.shape[:2]

        # Downscale large frames for faster detection, then scale boxes back up
        scale = 1.0
        if frame_w > self.detect_max_width:
            scale = self.detect_max_width / float(frame_w)
            resized_w = self.detect_max_width
            resized_h = max(1, int(round(frame_h * scale)))
            detect_image = cv2.resize(
                frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized_w, resized_h = frame_w, frame_h
            detect_image = frame

        # YuNet requires its input_size to match the current image dimensions
        if (resized_w, resized_h) != self._input_size:
            self._input_size = (resized_w, resized_h)
            self._detector.setInputSize(self._input_size)

        # Each detected face row contains: [x, y, w, h, ...landmarks..., score]
        _, faces = self._detector.detect(detect_image)
        if faces is None or len(faces) == 0:
            return None

        # Pick the face with the largest bounding-box area (closest to camera)
        largest_face = max(faces, key=lambda row: float(row[2]) * float(row[3]))
        x, y, w, h = largest_face[:4]

        # Scale coordinates back to the original webcam frame size
        inv_scale = 1.0 / scale
        orig_x = int(round(x * inv_scale))
        orig_y = int(round(y * inv_scale))
        orig_w = int(round(w * inv_scale))
        orig_h = int(round(h * inv_scale))

        if orig_w <= 0 or orig_h <= 0:
            return None

        return (orig_x, orig_y, orig_w, orig_h)
