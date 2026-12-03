"""Smile and open-mouth detection from mouth geometry.

Mouth Aspect Ratio (MAR), analogous to EAR, on the *inner* lip contour:

    MAR = |upper_inner_lip - lower_inner_lip| / |left_inner_corner - right_inner_corner|

Closed mouth -> MAR near 0. Wide open mouth -> MAR of 0.5 or more.

Smile: when you smile, the mouth corners pull outwards, so the mouth gets
wider. We divide mouth width by face width (cheek to cheek) so the value does
not depend on distance to the camera, and compare it against the person's own
neutral value measured just before the challenges start (a "baseline").
"""

import numpy as np

from .gesture import HoldGestureDetector

INNER_LIP_TOP, INNER_LIP_BOTTOM = 13, 14
INNER_LIP_RIGHT, INNER_LIP_LEFT = 78, 308
MOUTH_RIGHT, MOUTH_LEFT = 61, 291      # outer mouth corners
FACE_RIGHT, FACE_LEFT = 234, 454       # cheek edges


def _dist(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a, :2] - points[b, :2]))


def mouth_aspect_ratio(points: np.ndarray) -> float:
    """MAR = inner-lip opening height / inner-lip width."""
    width = _dist(points, INNER_LIP_RIGHT, INNER_LIP_LEFT)
    return _dist(points, INNER_LIP_TOP, INNER_LIP_BOTTOM) / width if width > 1e-6 else 0.0


def mouth_width_ratio(points: np.ndarray) -> float:
    """Mouth width (corner to corner) divided by face width (cheek to cheek)."""
    face = _dist(points, FACE_RIGHT, FACE_LEFT)
    return _dist(points, MOUTH_RIGHT, MOUTH_LEFT) / face if face > 1e-6 else 0.0


def smile_threshold(config, baseline: float | None) -> float:
    """Width ratio that counts as a smile: relative to baseline if we have one."""
    if baseline is None:
        return config.smile_width_ratio
    return baseline * config.smile_gain


def smile_detector(config, baseline: float | None) -> HoldGestureDetector:
    """Detector for 'smile': mouth clearly wider than the neutral face."""
    threshold = smile_threshold(config, baseline)
    def is_active(f): return f.mouth_width_ratio >= threshold
    def is_neutral(f): return f.mouth_width_ratio < threshold
    return HoldGestureDetector(is_active, is_neutral, config.hold_frames)


def mouth_open_detector(config) -> HoldGestureDetector:
    """Detector for 'open your mouth': MAR goes from closed to open."""
    def is_active(f): return f.mar >= config.mar_open
    def is_neutral(f): return f.mar < config.mar_closed
    return HoldGestureDetector(is_active, is_neutral, config.hold_frames)
