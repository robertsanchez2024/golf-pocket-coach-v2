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


@pytest.mark.parametrize("pause", [2, 5, 10])
def test_raising_a_hand_soon_after_the_finish_is_not_a_swing(pause):
    """Otherwise the hit would count as a setup, and the finish as a backswing."""
    assert find_setup(looks(STILL, SWING, [-0.9] * pause, [0.1] * 5)) == find_setup(looks(STILL, SWING))


def test_time_without_a_body_still_counts():
    """The second swing looks quick, but nobody was found for 5 seconds between its backswing and its finish."""
    body = looks(STILL, SWING, STILL, BACKSWING, HIT, FINISH, frames_apart=1)
    gone = len(STILL + SWING + STILL + BACKSWING) + 1
    body = [replace(b, frame_number=b.frame_number + (150 if i >= gone else 0)) for i, b in enumerate(body)]
    assert find_setup(body) == find_setup(looks(STILL, SWING, frames_apart=1))


@pytest.mark.filterwarnings("error")  # dividing by zero is only a warning in NumPy
def test_shoulders_moving_past_still_hands_is_not_a_crash():
    """Bending down and up twice: the hands go from low to high without moving."""
    shoulder_heights = [-100.0] * 20 + [20.0] * 3 + [-100.0] * 2 + [20.0] * 3
    still = np.array([0.0, 0])
    body = [Look(i, np.array([0.0, y]), still, still) for i, y in enumerate(shoulder_heights)]
    find_setup(body)


@pytest.mark.parametrize("bad", [10, 25, 28, 38])
def test_one_look_with_hands_wrongly_high_does_not_matter(bad):
    swing = BACKSWING + [-0.2, -0.9, -0.9, -0.9, -0.8] + FINISH
    body = looks(STILL, swing)
    expected = find_setup(body)
    body[bad] = replace(body[bad], hands=np.array([50.0, -150]))
    assert find_setup(body) == expected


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
        [[0.3] * 10, [0.1, -0.2, -0.5, -0.8, -0.9], FINISH, STAND],  # the same, and stands around after
    ],
)
def test_no_full_swing(parts):
    assert find_setup(looks(*parts)) is None


def test_body_without_a_size_is_not_a_crash():
    point = np.array([5.0, 5])
    assert find_setup([Look(i, point, point, point) for i in range(20)]) is None
