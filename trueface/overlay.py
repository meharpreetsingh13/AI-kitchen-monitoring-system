"""Drawing helpers for the demo window (pure OpenCV, no logic)."""

import cv2
import numpy as np

GREEN, RED, WHITE, YELLOW, BLACK = (0, 200, 0), (0, 0, 220), (255, 255, 255), (0, 220, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(frame, text, org, scale=0.7, color=WHITE, thickness=2):
    cv2.putText(frame, text, org, FONT, scale, BLACK, thickness + 3, cv2.LINE_AA)  # outline
    cv2.putText(frame, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_instruction(frame: np.ndarray, text: str, seconds_left: float | None) -> None:
    """Big instruction at the top, countdown on the right."""
    _text(frame, text, (20, 45), scale=1.0, color=YELLOW, thickness=2)
    if seconds_left is not None:
        width = frame.shape[1]
        _text(frame, f"{seconds_left:4.1f}s", (width - 120, 45), scale=1.0)


def draw_values(frame: np.ndarray, lines: list[str]) -> None:
    """Small live readouts (EAR, yaw, MAR...) in the bottom-left corner."""
    height = frame.shape[0]
    for i, line in enumerate(reversed(lines)):
        _text(frame, line, (20, height - 20 - 28 * i), scale=0.6, thickness=1)


def draw_banner(frame: np.ndarray, passed: bool, detail: str) -> None:
    """Green PASS or red FAIL banner across the middle of the frame."""
    height, width = frame.shape[:2]
    top, bottom = height // 2 - 50, height // 2 + 50
    cv2.rectangle(frame, (0, top), (width, bottom), GREEN if passed else RED, -1)
    _text(frame, "PASS" if passed else "FAIL", (30, top + 60), scale=1.6, thickness=3)
    _text(frame, detail, (220, top + 58), scale=0.65, thickness=1)
    _text(frame, "r = restart   q = quit", (30, bottom + 35), scale=0.6, thickness=1)
