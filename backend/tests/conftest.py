import struct

import cv2
import numpy as np
import pytest

from app import app


@pytest.fixture
def upload_dir(tmp_path):
    """Point the app at an empty temporary folder, so tests never touch real uploads."""
    original = app.config["UPLOAD_DIR"]
    app.config["UPLOAD_DIR"] = str(tmp_path)
    yield tmp_path
    app.config["UPLOAD_DIR"] = original


@pytest.fixture
def client(upload_dir):
    return app.test_client()


def add_rotation_tag(video: bytes, turn: int) -> bytes:
    """Add the tag phones use to say "turn this video before showing it". OpenCV can read it but not write it."""
    data = bytearray(video)
    matrix = data.index(b"tkhd") + 4 + 40  # where the track header keeps its 3x3 rotation matrix
    sin = {90: 1, 270: -1}[turn] << 16
    data[matrix : matrix + 36] = struct.pack(">9i", 0, sin, 0, -sin, 0, 0, 0, 0, 1 << 30)
    return bytes(data)


@pytest.fixture
def make_video(tmp_path_factory):
    """Write a small real video with no person in it. With movement=True, the screen flashes halfway through.

    With stored_turned, it's saved like a phone saves portrait video: sideways, with a tag saying how far to turn it.
    Its top third is bright when shown upright.
    """

    def make(
        movement: bool, frames: int = 60, size: tuple[int, int] = (160, 120), stored_turned: int | None = None
    ) -> bytes:
        path = tmp_path_factory.mktemp("video") / "clip.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
        assert writer.isOpened()
        for i in range(frames):
            flash = movement and i >= frames // 2 and (i // 5) % 2 == 0
            frame = np.full((size[1], size[0], 3), 255 if flash else 0, np.uint8)
            if stored_turned == 90:
                frame[:, : size[0] // 3] = 255  # turning right by 90 degrees moves the left edge to the top
            elif stored_turned == 270:
                frame[:, -size[0] // 3 :] = 255
            writer.write(frame)
        writer.release()
        video = path.read_bytes()
        return add_rotation_tag(video, stored_turned) if stored_turned else video

    return make
