"""The five challenge types, their detectors, and the result dataclasses."""

from dataclasses import dataclass, field
from enum import Enum

from .blink import BlinkChallengeDetector
from .head_pose import turn_detector
from .mouth import mouth_open_detector, smile_detector


class Challenge(Enum):
    """A random instruction. The value is the text shown to the user."""

    BLINK_TWICE = "Blink twice"
    TURN_LEFT = "Turn your head LEFT"
    TURN_RIGHT = "Turn your head RIGHT"
    SMILE = "Smile"
    OPEN_MOUTH = "Open your mouth"


def make_detector(challenge: Challenge, config, baseline: float | None = None):
    """Create a fresh detector object for one challenge.

    Every detector has the same interface: `update(features) -> bool`,
    returning True on the frame where the challenge is completed.
    """
    if challenge is Challenge.BLINK_TWICE:
        return BlinkChallengeDetector(config)
    if challenge is Challenge.TURN_LEFT:
        return turn_detector("left", config)
    if challenge is Challenge.TURN_RIGHT:
        return turn_detector("right", config)
    if challenge is Challenge.SMILE:
        return smile_detector(config, baseline)
    return mouth_open_detector(config)


@dataclass
class ChallengeResult:
    """Outcome of one challenge."""

    challenge: Challenge
    passed: bool
    response_time_s: float | None = None   # seconds from instruction to completion
    reason: str | None = None              # why it failed, if it failed


@dataclass
class LivenessResult:
    """Outcome of a whole liveness session."""

    passed: bool
    challenges: list[ChallengeResult] = field(default_factory=list)
    failure_reason: str | None = None

    @property
    def response_times(self) -> list[float]:
        """Response times of the challenges that were passed."""
        return [c.response_time_s for c in self.challenges if c.response_time_s is not None]
