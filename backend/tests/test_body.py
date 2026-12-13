from types import SimpleNamespace

import mediapipe as mp
import numpy as np

from body import follow_body


def test_follow_body_takes_the_middle_and_skips_frames_without_anyone(monkeypatch):
    spots = {
        "LEFT_SHOULDER": (0.2, 0.1),
        "RIGHT_SHOULDER": (0.4, 0.3),
        "LEFT_HIP": (0.1, 0.5),
        "RIGHT_HIP": (0.3, 0.5),
        "LEFT_WRIST": (0.5, 0.6),
        "RIGHT_WRIST": (0.7, 0.8),
    }
    points = [spots.get(joint.name, (0, 0)) for joint in mp.solutions.pose.PoseLandmark]
    someone = SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y) for x, y in points])
    found = iter([someone, None, someone])

    class FakePose:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def process(self, _):
            return SimpleNamespace(pose_landmarks=next(found))

    monkeypatch.setattr("mediapipe.solutions.pose.Pose", FakePose)
    picture = np.zeros((100, 200, 3), np.uint8)
    looks = follow_body([(0, picture), (2, picture), (4, picture)])

    assert [look.frame_number for look in looks] == [0, 4]
    np.testing.assert_allclose(looks[1].shoulders, (60, 20))
    np.testing.assert_allclose(looks[1].hips, (40, 50))
    np.testing.assert_allclose(looks[1].hands, (120, 70))
