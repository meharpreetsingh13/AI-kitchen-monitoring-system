"""All tunable thresholds of TrueFace in one place.

Every number that decides "did the user do it?" lives in `LivenessConfig`.
To tune the system, record a session with `demo_liveness.py --record out.csv`,
look at the feature values (see README, "Tuning thresholds"), and change the
defaults here (or pass a modified copy with `dataclasses.replace`).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LivenessConfig:
    """Thresholds for the detectors and timing rules for the challenge engine."""

    # --- Blink (Eye Aspect Ratio) -------------------------------------------
    ear_closed: float = 0.20            # EAR below this -> eye counts as closed
    ear_open: float = 0.25              # EAR above this -> eye counts as open again
    blink_min_closed_frames: int = 2    # shorter dips are treated as noise
    blink_max_closed_frames: int = 15   # longer closures are not a blink
    blinks_required: int = 2            # "blink twice"

    # --- Head turn (yaw from solvePnP, degrees) ------------------------------
    yaw_left_deg: float = 20.0          # yaw >= +this  -> head turned to user's left
    yaw_right_deg: float = 20.0         # yaw <= -this  -> head turned to user's right
    yaw_neutral_deg: float = 10.0       # |yaw| below this counts as facing the camera
    flip_yaw: bool = False              # set True if your camera driver mirrors the image

    # --- Mouth (Mouth Aspect Ratio and mouth width / face width) -------------
    mar_open: float = 0.35              # MAR above this -> mouth open
    mar_closed: float = 0.15            # MAR below this -> mouth closed (neutral)
    smile_gain: float = 1.10            # smile = width ratio >= 110 % of neutral baseline
    smile_width_ratio: float = 0.45     # fallback absolute threshold if no baseline

    # --- Gestures in general --------------------------------------------------
    hold_frames: int = 3                # a pose must be held this many frames in a row

    # --- Session / state machine ----------------------------------------------
    num_challenges: int = 3
    challenge_timeout_s: float = 5.0
    face_lost_timeout_s: float = 1.0
    settle_time_s: float = 0.5          # face must be steady this long before starting
    max_faces: int = 1

    def __post_init__(self) -> None:
        if self.ear_open < self.ear_closed:
            raise ValueError("ear_open must be >= ear_closed (hysteresis)")
        if self.mar_closed > self.mar_open:
            raise ValueError("mar_closed must be <= mar_open")
        if not 1 <= self.num_challenges <= 5:
            raise ValueError("num_challenges must be between 1 and 5")
