"""Angles of the body at setup, in degrees. All 2D, as seen in the picture (docs/adr/0001)."""

import numpy as np

from body import Body

UP = np.array([0.0, -1.0])  # y grows downward in a picture


def hip_hinge(body: Body) -> float:
    """How far the torso leans from vertical. Standing upright is 0.

    Vertical means the picture's own edge, so a tilted phone changes this angle.
    """
    return angle_between(body.mid_shoulder - body.mid_hip, UP)


def knee_flex(body: Body) -> float:
    """How far the near knee bends. A straight leg is 0.

    Only the near knee: the far one is mostly hidden, and averaging can make two bad knees look good.
    """
    return 180 - angle_between(body.near_hip - body.near_knee, body.near_ankle - body.near_knee)


def arm_hang(body: Body) -> float | None:
    """How far the near arm is from hanging straight down, from the shoulder to the wrist. None if we can't see it.

    Positive means the hands reach toward the ball, negative means they're closer to the body. Like hip_hinge, a tilted
    phone changes this angle.
    """
    # There is no angle between two joints on the same spot.
    if body.near_wrist is None or np.array_equal(body.near_wrist, body.near_shoulder):
        return None
    across, down = body.near_wrist - body.near_shoulder
    toward_ball = across if body.facing == "right" else -across
    return float(np.degrees(np.arctan2(toward_ball, down)))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    cos_angle = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
