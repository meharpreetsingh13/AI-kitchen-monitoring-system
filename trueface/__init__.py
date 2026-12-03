"""TrueFace - training-free challenge-response liveness detection.

Typical use:

    from trueface import LivenessEngine, extract_features
    engine = LivenessEngine()
    state = engine.update(features, num_faces, timestamp_s)   # once per frame
    if engine.result: print(engine.result.passed)
"""

from .challenges import Challenge, ChallengeResult, LivenessResult
from .config import LivenessConfig
from .engine import LivenessEngine, State
from .features import FrameFeatures, extract_features, landmarks_to_pixels

__all__ = [
    "Challenge", "ChallengeResult", "LivenessResult", "LivenessConfig",
    "LivenessEngine", "State", "FrameFeatures", "extract_features", "landmarks_to_pixels",
]
