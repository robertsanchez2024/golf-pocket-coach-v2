import numpy as np
import pytest

from angles import hip_hinge, knee_flex
from body import Body


def body(shoulder=(100, 0), knee=(100, 200), ankle=(100, 300)) -> Body:
    """Someone standing straight, with the hips at (100, 100). Change a joint to bend them."""
    s, h, k, a = (np.array(p, float) for p in (shoulder, (100, 100), knee, ankle))
    return Body(left_shoulder=s, right_shoulder=s, left_hip=h, right_hip=h, near_hip=h, near_knee=k, near_ankle=a)


def test_standing_straight_is_zero():
    assert hip_hinge(body()) == pytest.approx(0)
    assert knee_flex(body()) == pytest.approx(0)


@pytest.mark.parametrize("shoulder, degrees", [((200, 0), 45), ((0, 0), 45), ((200, 100), 90)])
def test_hip_hinge_is_the_lean_from_vertical_either_way(shoulder, degrees):
    assert hip_hinge(body(shoulder=shoulder)) == pytest.approx(degrees)


@pytest.mark.parametrize("ankle, degrees", [((0, 300), 45), ((200, 300), 45), ((0, 200), 90)])
def test_knee_flex_is_the_bend_from_a_straight_leg(ankle, degrees):
    assert knee_flex(body(ankle=ankle)) == pytest.approx(degrees)


@pytest.mark.parametrize("joint, y", [("shoulder", 0), ("hip", 100)])
def test_hip_hinge_uses_the_middle_of_both_sides(joint, y):
    apart = {f"left_{joint}": np.array([50.0, y]), f"right_{joint}": np.array([150.0, y])}
    assert hip_hinge(Body(**{**vars(body()), **apart})) == pytest.approx(0)
