import numpy as np
import pytest

from angles import arm_hang, hip_hinge, knee_flex
from body import Body


def body(shoulder=(100, 0), knee=(100, 200), ankle=(100, 300), wrist=None) -> Body:
    """Someone standing straight, with the hips at (100, 100). Change a joint to bend them."""
    s, h, k, a = (np.array(p, float) for p in (shoulder, (100, 100), knee, ankle))
    w = None if wrist is None else np.array(wrist, float)
    return Body(near_shoulder=s, far_shoulder=s, near_hip=h, far_hip=h, near_knee=k, near_ankle=a, near_wrist=w)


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
    apart = {f"near_{joint}": np.array([50.0, y]), f"far_{joint}": np.array([150.0, y])}
    assert hip_hinge(Body(**{**vars(body()), **apart})) == pytest.approx(0)


# The shoulder is at (150, 0) facing right and at (50, 0) facing left, both leaning over hips at (100, 100).
@pytest.mark.parametrize("across, down, degrees", [(0, 100, 0), (100, 100, 45), (-100, 100, -45), (100, 0, 90)])
@pytest.mark.parametrize("shoulder_x, toward_ball", [(150, 1), (50, -1)])
def test_arm_hang_is_positive_toward_the_ball_whichever_way_they_face(shoulder_x, toward_ball, across, down, degrees):
    wrist = (shoulder_x + across * toward_ball, down)
    assert arm_hang(body(shoulder=(shoulder_x, 0), wrist=wrist)) == pytest.approx(degrees)


def test_arm_hang_uses_the_near_shoulder():
    apart = {"near_shoulder": np.array([140.0, 0]), "far_shoulder": np.array([160.0, 0])}
    assert arm_hang(Body(**{**vars(body(wrist=(140, 100))), **apart})) == pytest.approx(0)


@pytest.mark.parametrize("wrist", [None, (100, 0)])
def test_no_arm_hang_without_a_wrist_apart_from_the_shoulder(wrist):
    assert arm_hang(body(wrist=wrist)) is None
