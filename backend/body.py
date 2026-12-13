"""Finding the golfer's body in pictures. Only this module knows about MediaPipe."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from errors import VideoError

# A joint scoring lower than this is probably hidden. In a clear side view the near leg scores above 0.9.
MIN_VISIBILITY = 0.5

# Shoulder width divided by torso length. From the golfer's side one shoulder hides the other, so it's close to 0.
# On 98 GolfDB clips it was at most 0.26 from the side and at least 0.59 from the front, not counting one clip whose
# label looks wrong.
MAX_SHOULDER_WIDTH = 0.5


@dataclass(frozen=True)
class Body:
    """The joints we measure, as (x, y) in pixels. y grows downward.

    find_body only returns one when every joint is really in the picture. The near leg is the one facing the camera.
    """

    left_shoulder: np.ndarray
    right_shoulder: np.ndarray
    left_hip: np.ndarray
    right_hip: np.ndarray
    near_hip: np.ndarray
    near_knee: np.ndarray
    near_ankle: np.ndarray

    @property
    def mid_shoulder(self) -> np.ndarray:
        return (self.left_shoulder + self.right_shoulder) / 2

    @property
    def mid_hip(self) -> np.ndarray:
        return (self.left_hip + self.right_hip) / 2

    @property
    def seen_from_the_side(self) -> bool:
        """Whether the camera is at the golfer's side. From the front or back, bending doesn't show in the picture."""
        shoulder_width = np.linalg.norm(self.left_shoulder - self.right_shoulder)
        torso_length = np.linalg.norm(self.mid_shoulder - self.mid_hip)
        return bool(shoulder_width <= MAX_SHOULDER_WIDTH * torso_length)


@dataclass(frozen=True)
class Look:
    """Roughly where the golfer is in one frame of the video. Each point is the middle of the left and right one."""

    frame_number: int
    shoulders: np.ndarray
    hips: np.ndarray
    hands: np.ndarray


def follow_body(frames: Iterable[tuple[int, np.ndarray]]) -> list[Look]:
    """Follow the golfer through (frame number, upright picture) pairs. Skips frames where nobody is found.

    Unlike find_body, this accepts joints MediaPipe had to guess: in a swing, the body often hides the hands.
    """
    looks = []
    # static_image_mode=False lets MediaPipe use the last frame to find the body in the next one, which is faster.
    with mp.solutions.pose.Pose(static_image_mode=False) as pose:
        for frame_number, picture in frames:
            results = pose.process(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
            if not results.pose_landmarks:
                continue
            landmarks = results.pose_landmarks.landmark
            shoulders, hips, hands = (middle(landmarks, part, picture) for part in ("SHOULDER", "HIP", "WRIST"))
            looks.append(Look(frame_number, shoulders, hips, hands))
    return looks


def middle(landmarks: Any, part: str, picture: np.ndarray) -> np.ndarray:
    """The point between the left and right joint, in pixels."""
    left, right = (landmarks[mp.solutions.pose.PoseLandmark[f"{side}_{part}"]] for side in ("LEFT", "RIGHT"))
    height, width = picture.shape[:2]
    return np.array([(left.x + right.x) / 2 * width, (left.y + right.y) / 2 * height])


def find_body(picture: np.ndarray) -> Body:
    """Find the golfer in an upright picture. Raises VideoError if a joint we measure is hidden or out of frame."""
    with mp.solutions.pose.Pose(static_image_mode=True) as pose:
        results = pose.process(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
        raise no_golfer()

    landmarks = results.pose_landmarks.landmark
    height, width = picture.shape[:2]

    def joint(name: str) -> Any:
        return landmarks[mp.solutions.pose.PoseLandmark[name]]

    def leg_visibility(side: str) -> float:
        return min(joint(f"{side}_{part}").visibility for part in ("HIP", "KNEE", "ANKLE"))

    def point(name: str) -> np.ndarray:
        """MediaPipe gives x as a fraction of the width and y as a fraction of the height. Those are different units
        unless the video is square, so an angle between them would change with the video's shape."""
        found = joint(name)
        # MediaPipe guesses the joints it can't see, so check that this one is really in the picture.
        if not (found.visibility >= MIN_VISIBILITY and 0 <= found.x <= 1 and 0 <= found.y <= 1):
            raise no_golfer()
        return np.array([found.x * width, found.y * height])

    # The near leg hides the other one, so MediaPipe sees it better.
    near = max(("LEFT", "RIGHT"), key=leg_visibility)
    body = Body(
        left_shoulder=point("LEFT_SHOULDER"),
        right_shoulder=point("RIGHT_SHOULDER"),
        left_hip=point("LEFT_HIP"),
        right_hip=point("RIGHT_HIP"),
        near_hip=point(f"{near}_HIP"),
        near_knee=point(f"{near}_KNEE"),
        near_ankle=point(f"{near}_ANKLE"),
    )

    # There is no angle between two joints on the same spot.
    for a, b in (
        (body.mid_shoulder, body.mid_hip),
        (body.near_hip, body.near_knee),
        (body.near_knee, body.near_ankle),
    ):
        if np.array_equal(a, b):
            raise no_golfer()
    return body


def no_golfer() -> VideoError:
    return VideoError(
        "no_golfer",
        "We couldn't see your full body. Film from your side with the camera pointing at the target, "
        "and keep your head and feet in frame.",
    )
