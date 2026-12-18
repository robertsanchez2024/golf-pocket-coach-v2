"""Finding the setup before a swing, from where the golfer's hands are over time. Only math."""

from dataclasses import dataclass

import numpy as np

from body import Look

# How high the hands are above the shoulders, in torso lengths. Hanging arms are at about -1.
HANDS_HIGH = -0.1
HANDS_LOW = -0.55

# Between the backswing and the finish, the hands pass low quickly. In 50 GolfDB clips that took at most 1.75 times as
# long as the backswing. Someone who raises a hand again later, after the shot, took at least 5 times as long.
MAX_HIT_TIME = 3

# The hands start moving so gently that the start we measure is a bit late. Step back this many backswings.
STEP_BACK = 1.5

# How far before the hands come up to look for the start, as a multiple of the time they take to rise.
SEARCH_BACK = 8


@dataclass
class Stretch:
    """A part of the video where the hands stay high, or stay low. first and last are positions in the list of looks."""

    high: bool
    first: int
    last: int


def find_setup(looks: list[Look]) -> int | None:
    """The frame number of the setup before the last swing, or None if there is no full swing.

    A swing is hands high, then low, then high again: the top, the hit and the finish. Walking or standing around
    doesn't do that. The last swing counts, because practice swings come first. Every time is compared with the
    golfer's own backswing, so slow motion works too.
    """
    if not looks:
        return None
    torso = np.median([np.linalg.norm(look.shoulders - look.hips) for look in looks])
    if torso == 0:
        return None
    height = remove_spikes(np.array([look.shoulders[1] - look.hands[1] for look in looks]) / torso)
    hands = smooth(np.array([look.hands - look.hips for look in looks]) / torso)
    # Measure time in frames, not in looks: looks are missing where nobody was found.
    frames = np.array([look.frame_number for look in looks])

    found = None
    stretches = split_by_height(height)
    i = 0
    while i + 4 <= len(stretches):
        # High and low stretches always take turns, so starting on a low one gives low, high, low, high.
        setup, top, hit, finish = stretches[i : i + 4]
        if not setup.high:
            start = find_start(hands, frames, setup, top)
            backswing = frames[top.first] - frames[start]
            if frames[finish.first] - frames[top.last] <= MAX_HIT_TIME * backswing:
                still = np.abs(frames - (frames[start] - STEP_BACK * backswing)).argmin()
                found = looks[max(setup.first, int(still))].frame_number
                # Go past this swing. Otherwise its hit, its finish and a hand raised later look like another one.
                i += 4
                continue
        i += 1
    return found


def split_by_height(height: np.ndarray) -> list[Stretch]:
    """Stretches of high and low hands, in turn. Hands in between belong to neither."""
    stretches: list[Stretch] = []
    for i, h in enumerate(height):
        if HANDS_LOW <= h <= HANDS_HIGH:
            continue
        high = bool(h > HANDS_HIGH)
        if stretches and stretches[-1].high == high:
            stretches[-1].last = i
        else:
            stretches.append(Stretch(high, i, i))
    return stretches


def find_start(hands: np.ndarray, frames: np.ndarray, setup: Stretch, top: Stretch) -> int:
    """Where the backswing starts: the bend between hands that barely move and hands that move quickly to the top."""
    rise = frames[top.first] - frames[setup.last]
    begin = max(setup.first, int(np.searchsorted(frames, frames[setup.last] - SEARCH_BACK * rise)))
    path = hands[begin : top.first + 1]
    to_go = np.linalg.norm(path - path[-1], axis=1)  # distance left to the top
    if to_go.max() == 0:
        return setup.last
    # Going from (time 0, all of it left) to (time 1, none left), the bend is the point that sticks out the most.
    time = (frames[begin : top.first + 1] - frames[begin]) / (frames[top.first] - frames[begin])
    return begin + int(np.argmax(time + to_go / to_go.max()))


def remove_spikes(height: np.ndarray) -> np.ndarray:
    """Lower any look that is higher than both of its neighbors, because hands stay up for longer than one look.

    Single low looks stay: at full speed, the hit can be that short.
    """
    before, after = np.r_[-np.inf, height[:-1]], np.r_[height[1:], -np.inf]
    return np.minimum(height, np.maximum(before, after))


def smooth(points: np.ndarray) -> np.ndarray:
    """Replace each point with the median of itself and its neighbors, so one bad look doesn't matter."""
    return np.array([np.median(points[max(0, i - 1) : i + 2], axis=0) for i in range(len(points))])
