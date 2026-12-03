"""The challenge-response state machine.

    WAITING_FOR_FACE --(one face steady for settle_time_s)--> CHALLENGE_1
    CHALLENGE_n      --(detector completes)-----------------> CHALLENGE_n+1 ... -> PASS
    CHALLENGE_n      --(timeout / face lost > 1 s / 2+ faces)-> FAIL

The engine never reads a clock itself: every call to `update` passes the frame
timestamp `t` in seconds. That makes it deterministic, so it works the same on
a live webcam, on a video file, and in unit tests with synthetic frames.
"""

import random
import statistics
from enum import Enum

from .challenges import Challenge, ChallengeResult, LivenessResult, make_detector
from .config import LivenessConfig
from .features import FrameFeatures


class State(Enum):
    WAITING_FOR_FACE = "WAITING_FOR_FACE"
    CHALLENGE = "CHALLENGE"
    PASS = "PASS"
    FAIL = "FAIL"


class LivenessEngine:
    """Runs one liveness session: 3 random challenges, 5 s each."""

    def __init__(self, config: LivenessConfig | None = None, rng: random.Random | None = None):
        self.config = config or LivenessConfig()
        # SystemRandom uses the OS entropy source, so the order cannot be predicted
        # by whoever prepared a video. Tests pass a seeded Random instead.
        self.rng = rng or random.SystemRandom()
        self.reset()

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        """Start a new session with a fresh random set of challenges."""
        self.challenges: list[Challenge] = self.rng.sample(list(Challenge), self.config.num_challenges)
        self.state = State.WAITING_FOR_FACE
        self.index = 0
        self.results: list[ChallengeResult] = []
        self.result: LivenessResult | None = None
        self.baseline: float | None = None
        self._settle_start: float | None = None
        self._baseline_samples: list[float] = []
        self._challenge_start = 0.0
        self._lost_since: float | None = None
        self._detector = None

    def update(self, features: FrameFeatures | None, num_faces: int, t: float) -> State:
        """Process one frame. `features` is None when no single face was measured."""
        if self.state is State.WAITING_FOR_FACE:
            self._update_waiting(features, num_faces, t)
        elif self.state is State.CHALLENGE:
            self._update_challenge(features, num_faces, t)
        return self.state

    @property
    def current_challenge(self) -> Challenge | None:
        return self.challenges[self.index] if self.state is State.CHALLENGE else None

    @property
    def state_label(self) -> str:
        """Human-readable state, e.g. 'CHALLENGE_2'."""
        if self.state is State.CHALLENGE:
            return f"CHALLENGE_{self.index + 1}"
        return self.state.value

    def time_left(self, t: float) -> float:
        """Seconds remaining for the current challenge (0 if none running)."""
        if self.state is not State.CHALLENGE:
            return 0.0
        return max(0.0, self.config.challenge_timeout_s - (t - self._challenge_start))

    # ----------------------------------------------------------------- waiting
    def _update_waiting(self, features, num_faces, t) -> None:
        """Wait until exactly one face is visible and steady; record a neutral baseline."""
        if num_faces != 1 or features is None:
            self._settle_start = None
            self._baseline_samples.clear()
            return
        if self._settle_start is None:
            self._settle_start = t
        self._baseline_samples.append(features.mouth_width_ratio)
        if t - self._settle_start >= self.config.settle_time_s:
            self.baseline = statistics.median(self._baseline_samples)
            self._start_challenge(0, t)

    # -------------------------------------------------------------- challenges
    def _update_challenge(self, features, num_faces, t) -> None:
        """Check the failure rules first, then let the detector look at the frame."""
        cfg = self.config
        if num_faces > cfg.max_faces:
            return self._fail("multiple faces detected")
        if t - self._challenge_start > cfg.challenge_timeout_s:
            return self._fail(f"timeout ({cfg.challenge_timeout_s:.0f} s)")
        if num_faces == 0 or features is None:
            return self._handle_face_lost(t)
        self._lost_since = None
        if self._detector.update(features):
            self._complete_challenge(t)

    def _handle_face_lost(self, t: float) -> None:
        if self._lost_since is None:
            self._lost_since = t
        if t - self._lost_since > self.config.face_lost_timeout_s:
            self._fail(f"face lost for more than {self.config.face_lost_timeout_s:.1f} s")

    def _start_challenge(self, index: int, t: float) -> None:
        self.state = State.CHALLENGE
        self.index = index
        self._challenge_start = t
        self._lost_since = None
        self._detector = make_detector(self.challenges[index], self.config, self.baseline)

    def _complete_challenge(self, t: float) -> None:
        elapsed = t - self._challenge_start
        self.results.append(ChallengeResult(self.challenges[self.index], True, elapsed))
        if self.index + 1 < len(self.challenges):
            self._start_challenge(self.index + 1, t)
        else:
            self._finish(passed=True, reason=None)

    def _fail(self, reason: str) -> None:
        self.results.append(ChallengeResult(self.challenges[self.index], False, None, reason))
        self._finish(passed=False, reason=reason)

    def _finish(self, passed: bool, reason: str | None) -> None:
        self.state = State.PASS if passed else State.FAIL
        self.result = LivenessResult(passed, list(self.results), reason)
