"""Head-turn detection: estimate the yaw angle with cv2.solvePnP.

Idea: we know roughly where six facial points sit on an *average* 3D head
(nose tip, chin, outer eye corners, mouth corners). We also see where those
points land in the 2D image. `cv2.solvePnP` ("Perspective-n-Point") finds the
rotation and translation of the 3D head that best explains the 2D points.
From that rotation we read off the yaw = left/right rotation of the head.

Sign convention used everywhere in TrueFace:
    yaw > 0  -> the person turned their head to THEIR left
    yaw < 0  -> the person turned their head to THEIR right
(assuming the camera image is not mirrored; see `LivenessConfig.flip_yaw`).
"""

import math

import cv2
import numpy as np

from .gesture import HoldGestureDetector

# MediaPipe indices: nose tip, chin, right-eye outer corner, left-eye outer
# corner, right mouth corner, left mouth corner ("right" = person's right).
POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)

# Generic 3D face model in the same order (arbitrary units, roughly mm).
# Axes follow the camera convention: x to the image right, y down, z away
# from the camera. The nose tip is the origin and the closest point to the camera.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),            # nose tip
    (0.0, 330.0, 65.0),         # chin
    (-225.0, -170.0, 135.0),    # right eye outer corner (appears on image left)
    (225.0, -170.0, 135.0),     # left eye outer corner
    (-150.0, 150.0, 125.0),     # right mouth corner
    (150.0, 150.0, 125.0),      # left mouth corner
], dtype=np.float64)


def camera_matrix(width: int, height: int) -> np.ndarray:
    """Approximate pinhole camera: focal length ~ image width, centre in the middle."""
    focal = float(width)
    return np.array([[focal, 0, width / 2.0],
                     [0, focal, height / 2.0],
                     [0, 0, 1]], dtype=np.float64)


def estimate_yaw(image_points: np.ndarray, frame_size: tuple[int, int]) -> float:
    """Return head yaw in degrees from the six 2D points listed in POSE_LANDMARKS."""
    width, height = frame_size
    ok, rvec, _tvec = cv2.solvePnP(
        MODEL_POINTS, np.asarray(image_points, dtype=np.float64)[:, :2],
        camera_matrix(width, height), np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0
    rotation, _ = cv2.Rodrigues(rvec)
    # For a rotation about the vertical (y) axis, R[2,0] = -sin(angle).
    # With our axes a positive angle points the nose to the image left, which is
    # the person's right, so we negate to make "turned left" positive.
    angle = math.degrees(math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0))))
    return -angle


def turn_detector(direction: str, config) -> HoldGestureDetector:
    """Detector for 'turn head left' or 'turn head right'."""
    if direction == "left":
        def is_active(f): return f.yaw_deg >= config.yaw_left_deg
    elif direction == "right":
        def is_active(f): return f.yaw_deg <= -config.yaw_right_deg
    else:
        raise ValueError("direction must be 'left' or 'right'")

    def is_neutral(f): return abs(f.yaw_deg) < config.yaw_neutral_deg
    return HoldGestureDetector(is_active, is_neutral, config.hold_frames)
