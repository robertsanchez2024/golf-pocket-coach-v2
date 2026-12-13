from dataclasses import replace

import numpy as np
import pytest

from body import Look
from swing import find_setup

# How high the hands are above the shoulders, in torso lengths, about 15 times a second.
STILL = [-1.0] * 30
BACKSWING = [-0.95, -0.85, -0.7, -0.4, 0.0, 0.3]
HIT = [-0.2, -0.9, -0.8]
FINISH = [0.1, 0.3, 0.3, 0.2]
SWING = BACKSWING + HIT + FINISH
STAND = [-0.9] * 40


def looks(*parts: list[float], frames_apart: int = 2) -> list[Look]:
    """A golfer with hips at (0, 0) and shoulders 100 pixels above them. The hands move away as they go up."""
    heights = [h for part in parts for h in part]
    return [
        Look(i * frames_apart, np.array([0.0, -100]), np.array([0.0, 0]), np.array([100 * h, -100 - 100 * h]))
        for i, h in enumerate(heights)
    ]


def assert_setup_before(setup: int | None, swing_start: int, backswing: int):
    """The picked look is still, and close to the swing: at most two backswings before it."""
    assert setup is not None
    assert swing_start - 2 * backswing <= setup <= swing_start


def test_picks_the_still_moment_just_before_the_swing():
    assert_setup_before(find_setup(looks(STILL, SWING, frames_apart=1)), 30, len(BACKSWING))


def test_the_last_swing_counts_not_the_practice_swing():
    found = find_setup(looks(STILL, SWING, STILL, SWING, frames_apart=1))
    assert_setup_before(found, 30 + len(SWING) + 30, len(BACKSWING))


def test_slow_motion_works_the_same():
    slow = [np.repeat(part, 8).tolist() for part in (STILL, SWING)]
    assert_setup_before(find_setup(looks(*slow, frames_apart=1)), 8 * 30, 8 * len(BACKSWING))


@pytest.mark.parametrize("after", [STAND, STAND + [0.1] * 5, STAND + [0.1] * 5 + STAND])
def test_standing_or_raising_a_hand_after_the_shot_is_not_a_swing(after):
    assert find_setup(looks(STILL, SWING, after)) == find_setup(looks(STILL, SWING))


@pytest.mark.parametrize("bad", [20, 25, 28])
def test_one_bad_look_at_setup_does_not_matter(bad):
    body = looks(STILL, SWING)
    expected = find_setup(body)
    body[bad] = replace(body[bad], hands=np.array([-400.0, 40]))
    assert find_setup(body) == expected


def test_pausing_at_the_top_is_part_of_the_same_swing():
    paused = BACKSWING + [0.3] * 12 + HIT + FINISH
    assert_setup_before(find_setup(looks(STILL, paused, STAND, frames_apart=1)), 30, len(BACKSWING))


def test_returns_frame_numbers_when_frames_are_skipped():
    assert find_setup(looks(STILL, SWING, frames_apart=4)) == 4 * find_setup(looks(STILL, SWING, frames_apart=1))


def test_video_starting_just_before_the_swing():
    assert_setup_before(find_setup(looks([-1.0] * 2, SWING, frames_apart=1)), 2, len(BACKSWING))


@pytest.mark.parametrize(
    "parts",
    [
        [],
        [STILL],
        [STILL, BACKSWING],  # cut off before the hit
        [STILL, BACKSWING, HIT],  # cut off before the finish
        [BACKSWING[4:], HIT, FINISH],  # starts at the top
    ],
)
def test_no_full_swing(parts):
    assert find_setup(looks(*parts)) is None


def test_body_without_a_size_is_not_a_crash():
    point = np.array([5.0, 5])
    assert find_setup([Look(i, point, point, point) for i in range(20)]) is None
