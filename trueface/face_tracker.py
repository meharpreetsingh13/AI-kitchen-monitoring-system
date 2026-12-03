"""Thin wrapper around the MediaPipe Tasks FaceLandmarker (VIDEO running mode).

VIDEO mode is meant for a stream of frames: MediaPipe tracks the face from one
frame to the next instead of searching the whole image every time, which is
faster and steadier. It requires a timestamp (in milliseconds) that strictly
increases with every frame.

We ask for up to 2 faces so the engine can notice a second person and fail.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from .features import landmarks_to_pixels

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


@dataclass
class TrackResult:
    num_faces: int
    points: np.ndarray | None   # (478, 2) pixel landmarks of the first face, or None


class FaceTracker:
    """Detects face landmarks in BGR frames from OpenCV."""

    def __init__(self, model_path: Path = DEFAULT_MODEL, max_faces: int = 2):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python scripts/get_model.py")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> TrackResult:
        """Run the landmarker on one frame."""
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)   # must strictly increase
        self._last_ts = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        faces = result.face_landmarks
        if not faces:
            return TrackResult(0, None)
        height, width = frame_bgr.shape[:2]
        return TrackResult(len(faces), landmarks_to_pixels(faces[0], width, height))

    def close(self) -> None:
        self._landmarker.close()
