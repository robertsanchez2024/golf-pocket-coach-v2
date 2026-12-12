import cv2
import numpy as np
import pytest

from setup_frame import read_frame


@pytest.mark.parametrize("frame_number", [0, 1, 7, 19])
def test_reads_exactly_the_frame_asked_for(tmp_path, frame_number):
    """Each frame is 10 steps brighter than the last, so being off by one frame shows."""
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((120, 160, 3), 20 + i * 10, np.uint8))
    writer.release()

    assert read_frame(path, frame_number).mean() == pytest.approx(20 + frame_number * 10, abs=4)
