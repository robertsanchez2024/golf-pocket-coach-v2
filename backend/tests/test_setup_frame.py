import math

import cv2
import numpy as np
import pytest

from errors import VideoError
from setup_frame import open_video, read_frame, sample_frames


@pytest.fixture
def clip(tmp_path) -> str:
    """20 frames, each 10 steps brighter than the last, so being off by one frame shows."""
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((120, 160, 3), 20 + i * 10, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("frame_number", [0, 1, 7, 19])
def test_reads_exactly_the_frame_asked_for(clip, frame_number):
    assert read_frame(clip, frame_number).mean() == pytest.approx(20 + frame_number * 10, abs=4)


def test_a_video_that_ends_too_early_is_unreadable(clip):
    with pytest.raises(VideoError) as e:
        read_frame(clip, 20)
    assert e.value.code == "unreadable_video"


def sample(tmp_path, video: bytes) -> list[tuple[int, np.ndarray]]:
    path = tmp_path / "clip.mp4"
    path.write_bytes(video)
    cap = open_video(str(path))
    try:
        return list(sample_frames(cap))
    finally:
        cap.release()


@pytest.mark.parametrize("fps, every", [(10, 1), (30, 2), (60, 4), (240, 16)])
def test_looks_about_15_times_a_second(tmp_path, make_video, fps, every):
    frames = sample(tmp_path, make_video(frames=60, fps=fps))
    assert [number for number, _ in frames] == list(range(0, 60, every))


@pytest.mark.parametrize(
    "size, small", [((1280, 720), (640, 360)), ((720, 1280), (360, 640)), ((160, 120), (160, 120))]
)
def test_big_frames_are_shrunk_and_small_ones_are_not(tmp_path, make_video, size, small):
    _, picture = sample(tmp_path, make_video(frames=2, size=size))[0]
    assert (picture.shape[1], picture.shape[0]) == small


@pytest.mark.parametrize("fps", [0, 1000, 90000, math.nan, math.inf])
def test_impossible_frame_rate_is_treated_as_30(fps):
    class Video:
        left = 10

        def get(self, what):
            return fps if what == cv2.CAP_PROP_FPS else 100

        def grab(self):
            self.left -= 1
            return self.left >= 0

        def retrieve(self):
            return True, np.zeros((100, 100, 3), np.uint8)

    assert [number for number, _ in sample_frames(Video())] == [0, 2, 4, 6, 8]
