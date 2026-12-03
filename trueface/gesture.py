"""A small reusable detector for "hold a pose" challenges.

Turn-left, turn-right, smile and open-mouth all follow the same pattern:

1. First the face must be seen in a NEUTRAL state at least once.
2. Then the ACTIVE state (e.g. yaw > 20 deg) must be held for `hold_frames`
   consecutive frames.

Rule 1 is an important anti-spoofing detail: a printed photo of a person who
happens to have an open mouth would otherwise pass "open your mouth"
immediately. Requiring a neutral -> active *transition* means the face has to
actually move.
"""

from typing import Callable

Predicate = Callable[[object], bool]


class HoldGestureDetector:
    """Completes when the face goes from neutral to active and stays active."""

    def __init__(self, is_active: Predicate, is_neutral: Predicate, hold_frames: int):
        self.is_active = is_active
        self.is_neutral = is_neutral
        self.hold_frames = hold_frames
        self.seen_neutral = False
        self.active_frames = 0

    def update(self, features) -> bool:
        """Feed one frame of features; return True once the gesture is complete."""
        if not self.seen_neutral:
            self.seen_neutral = self.is_neutral(features)
            return False
        self.active_frames = self.active_frames + 1 if self.is_active(features) else 0
        return self.active_frames >= self.hold_frames
