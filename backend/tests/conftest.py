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


@pytest.fixture
def make_video(tmp_path_factory):
    """Write a small real video with no person in it. With movement=True, the screen flashes halfway through."""

    def make(movement: bool, frames: int = 60, size: tuple[int, int] = (160, 120)) -> bytes:
        path = tmp_path_factory.mktemp("video") / "clip.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
        assert writer.isOpened()
        for i in range(frames):
            flash = movement and i >= frames // 2 and (i // 5) % 2 == 0
            writer.write(np.full((size[1], size[0], 3), 255 if flash else 0, np.uint8))
        writer.release()
        return path.read_bytes()

    return make
