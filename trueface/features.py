"""Turn raw face landmarks into the handful of numbers the detectors need.

MediaPipe's FaceLandmarker returns 478 landmarks per face, in *normalized*
coordinates (x and y between 0 and 1). We convert them to pixels and compute:

* EAR for each eye           (blink detector)
* yaw angle in degrees       (head-turn detector)
* MAR and mouth/face width   (smile and mouth-open detectors)

Keeping this step separate means every detector works on plain numbers, so the
tests can feed synthetic values without a camera.
"""

from dataclasses import dataclass

import numpy as np

from .blink import LEFT_EYE, RIGHT_EYE, eye_aspect_ratio
from .head_pose import POSE_LANDMARKS, estimate_yaw
from .mouth import mouth_aspect_ratio, mouth_width_ratio


@dataclass(frozen=True)
class FrameFeatures:
    """Per-frame measurements for one face."""

    ear_left: float
    ear_right: float
    yaw_deg: float
    mar: float
    mouth_width_ratio: float

    @property
    def ear(self) -> float:
        """Average EAR of both eyes (people blink with both eyes)."""
        return (self.ear_left + self.ear_right) / 2.0


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe NormalizedLandmark objects to an (N, 2) pixel array."""
    return np.array([(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float64)


def extract_features(points: np.ndarray, frame_size: tuple[int, int],
                     flip_yaw: bool = False) -> FrameFeatures:
    """Compute all features from an (N, 2) array of pixel landmarks.

    `frame_size` is (width, height); it is needed for the camera model in solvePnP.
    """
    yaw = estimate_yaw(points[list(POSE_LANDMARKS)], frame_size)
    return FrameFeatures(
        ear_left=eye_aspect_ratio(points[list(LEFT_EYE)]),
        ear_right=eye_aspect_ratio(points[list(RIGHT_EYE)]),
        yaw_deg=-yaw if flip_yaw else yaw,
        mar=mouth_aspect_ratio(points),
        mouth_width_ratio=mouth_width_ratio(points),
    )
