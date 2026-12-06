"""
polaroid.py
-----------
Smooth bounding-box tracking and Polaroid-style frame rendering for OpenCV.

Includes:
1. `SmoothBoxTracker`: Uses Exponential Moving Average (EMA) to smooth out
   frame-to-frame detector jitter so the Polaroid frame glides naturally.
2. `overlay_polaroid_frame`: Draws a crisp white Polaroid border around the
   detected face (with a wider bottom chin) plus a soft drop shadow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

# Type aliases for clarity
BoundingBox = Tuple[int, int, int, int]  # (x, y, width, height)
Rect = Tuple[int, int, int, int]         # (x1, y1, x2, y2)


class SmoothBoxTracker:
    """
    Smooths a face bounding box over time using Exponential Moving Average (EMA).

    Why smooth `(center_x, center_y, width, height)` instead of `(x, y, w, h)`?
    Because smoothing the center and size independently prevents the box from
    drifting sideways when its width/height jitters slightly.
    """

    def __init__(
        self,
        position_alpha: float = 0.25,
        size_alpha: float = 0.15,
        max_missed_frames: int = 10,
    ) -> None:
        """
        Args:
            position_alpha: Smoothing factor for face center (0 < alpha <= 1).
                Lower values = smoother motion; higher values = faster response.
            size_alpha: Smoothing factor for face size (0 < alpha <= 1).
                Usually slightly lower than `position_alpha` so zoom feels steady.
            max_missed_frames: How many consecutive frames without a detection
                to keep showing the last smoothed box before hiding it.
        """
        self.position_alpha = position_alpha
        self.size_alpha = size_alpha
        self.max_missed_frames = max_missed_frames

        # Internal state stored as floats: (center_x, center_y, width, height)
        self._state: Optional[Tuple[float, float, float, float]] = None
        self._missed_frames: int = 0

    def update(self, detected_box: Optional[BoundingBox]) -> Optional[BoundingBox]:
        """
        Update the tracker with the newest detection (or `None` if no face seen).

        Returns the smoothed `(x, y, w, h)` box, or `None` if no face is active.
        """
        if detected_box is None:
            if self._state is None:
                return None

            self._missed_frames += 1
            if self._missed_frames > self.max_missed_frames:
                # Face has been gone long enough; reset so the next appearance snaps cleanly
                self._state = None
                self._missed_frames = 0
                return None
            return self._to_bounding_box(self._state)

        self._missed_frames = 0
        x, y, w, h = detected_box
        target_cx = x + w / 2.0
        target_cy = y + h / 2.0
        target_w = float(w)
        target_h = float(h)

        if self._state is None:
            # First detection: initialize immediately without lagging from (0, 0)
            self._state = (target_cx, target_cy, target_w, target_h)
        else:
            prev_cx, prev_cy, prev_w, prev_h = self._state
            # EMA formula: new = alpha * target + (1 - alpha) * previous
            cx = self.position_alpha * target_cx + (1.0 - self.position_alpha) * prev_cx
            cy = self.position_alpha * target_cy + (1.0 - self.position_alpha) * prev_cy
            sw = self.size_alpha * target_w + (1.0 - self.size_alpha) * prev_w
            sh = self.size_alpha * target_h + (1.0 - self.size_alpha) * prev_h
            self._state = (cx, cy, sw, sh)

        return self._to_bounding_box(self._state)

    @staticmethod
    def _to_bounding_box(state: Tuple[float, float, float, float]) -> BoundingBox:
        cx, cy, w, h = state
        x = int(round(cx - w / 2.0))
        y = int(round(cy - h / 2.0))
        return (x, y, max(1, int(round(w))), max(1, int(round(h))))


@dataclass(frozen=True)
class PolaroidGeometry:
    """Pixel rectangles for the inner photo cutout and outer white Polaroid card."""

    inner_rect: Rect  # (x1, y1, x2, y2) transparent window showing the face
    outer_rect: Rect  # (x1, y1, x2, y2) outer boundary of the white border
    photo_size: int   # Width/height of the square inner cutout


def compute_polaroid_geometry(
    face_box: BoundingBox,
    padding_scale: float = 1.45,
    side_border_ratio: float = 0.09,
    bottom_border_ratio: float = 0.30,
) -> PolaroidGeometry:
    """
    Calculate Polaroid frame rectangles sized proportionally around `face_box`.

    Classic Polaroid proportions use a nearly square photo window, slim white
    margins on the top/left/right, and a thicker white chin along the bottom.
    """
    fx, fy, fw, fh = face_box
    face_cx = fx + fw / 2.0
    # Shift the window center slightly upward so hair/forehead fit comfortably
    face_cy = fy + fh * 0.46

    photo_size = max(40, int(round(max(fw, fh) * padding_scale)))
    half = photo_size / 2.0

    ix1 = int(round(face_cx - half))
    iy1 = int(round(face_cy - half))
    ix2 = ix1 + photo_size
    iy2 = iy1 + photo_size

    side_border = max(6, int(round(photo_size * side_border_ratio)))
    bottom_border = max(18, int(round(photo_size * bottom_border_ratio)))

    ox1 = ix1 - side_border
    oy1 = iy1 - side_border
    ox2 = ix2 + side_border
    oy2 = iy2 + bottom_border

    return PolaroidGeometry(
        inner_rect=(ix1, iy1, ix2, iy2),
        outer_rect=(ox1, oy1, ox2, oy2),
        photo_size=photo_size,
    )


def _draw_clipped_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
) -> None:
    """Draw a filled rectangle safely clipped to `image` bounds."""
    h, w = image.shape[:2]
    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(w, x2)
    cy2 = min(h, y2)
    if cx2 > cx1 and cy2 > cy1:
        cv2.rectangle(image, (cx1, cy1), (cx2 - 1, cy2 - 1), color, thickness=-1)


def overlay_polaroid_frame(
    frame: np.ndarray,
    face_box: BoundingBox,
    caption: str = "",
    border_color: Tuple[int, int, int] = (248, 248, 245),
    shadow_opacity: float = 0.38,
) -> np.ndarray:
    """
    Overlay a Polaroid-style white frame with a soft drop shadow around `face_box`.

    Modifies and returns `frame` in place for maximum real-time performance.
    """
    frame_h, frame_w = frame.shape[:2]
    geom = compute_polaroid_geometry(face_box)
    ix1, iy1, ix2, iy2 = geom.inner_rect
    ox1, oy1, ox2, oy2 = geom.outer_rect

    # Scale drop-shadow offset and blur softness with the Polaroid size
    shadow_dx = max(4, int(round(geom.photo_size * 0.032)))
    shadow_dy = max(6, int(round(geom.photo_size * 0.044)))
    blur_radius = max(5, min(21, int(round(geom.photo_size * 0.04))))
    ksize = blur_radius * 2 + 1  # GaussianBlur requires an odd kernel size

    # Work inside a tightly bounded Region of Interest (ROI) so Gaussian blur
    # only processes the pixels around the Polaroid instead of the whole image.
    pad = ksize + max(abs(shadow_dx), abs(shadow_dy)) + 2
    roi_x1 = max(0, min(ox1, ox1 + shadow_dx) - pad)
    roi_y1 = max(0, min(oy1, oy1 + shadow_dy) - pad)
    roi_x2 = min(frame_w, max(ox2, ox2 + shadow_dx) + pad)
    roi_y2 = min(frame_h, max(oy2, oy2 + shadow_dy) + pad)

    if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
        return frame

    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
    roi_h, roi_w = roi.shape[:2]

    # Convert coordinates into ROI-local space
    lix1, liy1 = ix1 - roi_x1, iy1 - roi_y1
    lix2, liy2 = ix2 - roi_x1, iy2 - roi_y1
    lox1, loy1 = ox1 - roi_x1, oy1 - roi_y1
    lox2, loy2 = ox2 - roi_x1, oy2 - roi_y1

    # 1. Build and blur the drop-shadow mask around the outer card
    shadow_mask = np.zeros((roi_h, roi_w), dtype=np.float32)
    sx1 = max(0, lox1 + shadow_dx)
    sy1 = max(0, loy1 + shadow_dy)
    sx2 = min(roi_w, lox2 + shadow_dx)
    sy2 = min(roi_h, loy2 + shadow_dy)
    if sx2 > sx1 and sy2 > sy1:
        shadow_mask[sy1:sy2, sx1:sx2] = 1.0

    shadow_mask = cv2.GaussianBlur(shadow_mask, (ksize, ksize), sigmaX=0)

    # Keep the inner photo cutout bright and clear (no dark shadow over the face)
    cx1, cy1 = max(0, lix1), max(0, liy1)
    cx2, cy2 = min(roi_w, lix2), min(roi_h, liy2)
    if cx2 > cx1 and cy2 > cy1:
        shadow_mask[cy1:cy2, cx1:cx2] = 0.0

    # Blend the shadow onto the ROI (darkening pixels proportional to alpha)
    alpha = (shadow_mask * shadow_opacity)[..., np.newaxis]
    roi[:] = np.clip(roi.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)

    # 2. Draw the four white Polaroid border strips around the transparent cutout
    _draw_clipped_rect(roi, lox1, loy1, lox2, liy1, border_color)  # Top border
    _draw_clipped_rect(roi, lox1, liy2, lox2, loy2, border_color)  # Bottom chin
    _draw_clipped_rect(roi, lox1, liy1, lix1, liy2, border_color)  # Left border
    _draw_clipped_rect(roi, lix2, liy1, lox2, liy2, border_color)  # Right border

    # 3. Draw subtle 1px inner and outer edges so the white card stands out
    # cleanly even against light backgrounds
    edge_color = (210, 210, 205)
    cv2.rectangle(roi, (lix1, liy1), (lix2 - 1, liy2 - 1), edge_color, thickness=1)
    cv2.rectangle(roi, (lox1, loy1), (lox2 - 1, loy2 - 1), (225, 225, 220), thickness=1)

    # 4. Optional Polaroid caption centered in the bottom chin
    if caption:
        chin_height = loy2 - liy2
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, chin_height / 65.0)
        thickness = max(1, int(round(font_scale * 1.8)))
        (text_w, text_h), _ = cv2.getTextSize(caption, font, font_scale, thickness)

        text_x = lox1 + ((lox2 - lox1) - text_w) // 2
        text_y = liy2 + (chin_height + text_h) // 2
        cv2.putText(
            roi,
            caption,
            (text_x, text_y),
            font,
            font_scale,
            (60, 60, 65),
            thickness,
            cv2.LINE_AA,
        )

    return frame
