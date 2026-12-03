"""Blink detection with the Eye Aspect Ratio (EAR).

EAR (Soukupova & Cech, 2016) uses six points around one eye:

        p2   p3
    p1          p4
        p6   p5

    EAR = ( |p2 - p6| + |p3 - p5| ) / ( 2 * |p1 - p4| )

The numerator is the eye *height* (two vertical distances), the denominator
the eye *width*. With the eye open EAR is roughly 0.25-0.35; when the eye
closes the height collapses and EAR drops towards 0.05-0.15. Because it is a
ratio it does not depend on how far the face is from the camera.

A blink = EAR goes below `ear_closed` for a few frames, then rises above
`ear_open` again. Using two thresholds (hysteresis) stops noise around a
single threshold from being counted as many blinks.
"""

import numpy as np

# MediaPipe face-mesh indices, ordered p1..p6 as in the diagram above.
# "Left"/"right" are from the person's point of view.
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """Return the EAR for six (x, y) eye points ordered p1..p6."""
    p1, p2, p3, p4, p5, p6 = np.asarray(eye, dtype=np.float64)[:, :2]
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / (2.0 * horizontal))


class BlinkCounter:
    """Counts blinks from a stream of EAR values (one value per frame)."""

    def __init__(self, ear_closed: float, ear_open: float,
                 min_closed_frames: int, max_closed_frames: int):
        self.ear_closed = ear_closed
        self.ear_open = ear_open
        self.min_closed_frames = min_closed_frames
        self.max_closed_frames = max_closed_frames
        self.closed_frames = 0
        self.count = 0

    def update(self, ear: float) -> int:
        """Feed one EAR value; return the total number of blinks so far."""
        if ear < self.ear_closed:
            self.closed_frames += 1
        elif ear >= self.ear_open:
            if self.min_closed_frames <= self.closed_frames <= self.max_closed_frames:
                self.count += 1
            self.closed_frames = 0
        # Between the two thresholds: keep waiting, change nothing.
        return self.count


class BlinkChallengeDetector:
    """Challenge detector: completes after `required` blinks."""

    def __init__(self, config):
        self.required = config.blinks_required
        self.counter = BlinkCounter(config.ear_closed, config.ear_open,
                                    config.blink_min_closed_frames,
                                    config.blink_max_closed_frames)

    def update(self, features) -> bool:
        return self.counter.update(features.ear) >= self.required
