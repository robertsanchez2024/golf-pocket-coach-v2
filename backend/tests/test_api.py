import io
import math

import pytest

from app import app
from pose_landmarks import PoseLandmarkExtractor


def upload(client, content: bytes = b"video", name: str = "swing.mp4"):
    return client.post("/api/upload", data={"file": (io.BytesIO(content), name)})


def analyze(client, content: bytes):
    video_id = upload(client, content).json["videoId"]
    return client.post("/api/analyze", json={"videoId": video_id})


# Upload

def test_same_name_uploads_do_not_overwrite_each_other(client, upload_dir):
    first = upload(client, b"one", "IMG_1.mov").json["videoId"]
    second = upload(client, b"two", "IMG_1.mov").json["videoId"]

    assert (upload_dir / f"{first}.mov").read_bytes() == b"one"
    assert (upload_dir / f"{second}.mov").read_bytes() == b"two"


def test_path_in_the_file_name_is_ignored(client, upload_dir):
    res = upload(client, name="../../evil.mp4")

    assert res.status_code == 201
    assert [p.name for p in upload_dir.iterdir()] == [f"{res.json['videoId']}.mp4"]


def test_wrong_file_type_is_rejected(client, upload_dir):
    res = upload(client, name="notes.txt")

    assert (res.status_code, res.json["code"]) == (400, "wrong_type")
    assert list(upload_dir.iterdir()) == []


def test_missing_file_is_rejected(client):
    res = client.post("/api/upload")
    assert (res.status_code, res.json["code"]) == (400, "no_file")


def test_too_big_upload_is_rejected(client, upload_dir, monkeypatch):
    monkeypatch.setitem(app.config, "MAX_CONTENT_LENGTH", 1000)
    res = upload(client, b"x" * 2000)

    assert (res.status_code, res.json["code"]) == (413, "too_big")
    assert list(upload_dir.iterdir()) == []


# Analyze

@pytest.mark.parametrize("video_id", ["../secret", "../secret.mp4", "a" * 32, "", None, 5, ["a"]])
def test_only_known_ids_are_opened(client, upload_dir, video_id):
    (upload_dir.parent / "secret.mp4").write_bytes(b"private")

    res = client.post("/api/analyze", json={"videoId": video_id})
    assert (res.status_code, res.json["code"]) == (404, "video_not_found")


@pytest.mark.parametrize("body", ["", "not json", "[]", "null"])
def test_bad_request_body_does_not_crash(client, body):
    res = client.post("/api/analyze", data=body, content_type="application/json")
    assert (res.status_code, res.json["code"]) == (404, "video_not_found")


def test_file_that_is_not_really_a_video(client):
    res = analyze(client, b"just text")
    assert (res.status_code, res.json["code"]) == (400, "unreadable_video")


def test_video_without_movement(client, make_video):
    res = analyze(client, make_video(movement=False))
    assert (res.status_code, res.json["code"]) == (400, "no_setup")


def test_video_without_a_golfer(client, make_video):
    res = analyze(client, make_video(movement=True))
    assert (res.status_code, res.json["code"]) == (400, "no_golfer")


def test_unexpected_crash_returns_json_without_details(client, monkeypatch):
    def crash(_):
        raise RuntimeError("secret details")

    monkeypatch.setattr("app.analyze_video", crash)
    res = analyze(client, b"video")

    assert (res.status_code, res.json["code"]) == (500, "server_error")
    assert "secret" not in res.text


def fake_golfer(hinge_deg: float):
    """Stand in for MediaPipe: a body with straight legs, bent forward by hinge_deg."""
    lean = math.radians(hinge_deg)
    points = {"Ankle": (0.5, 0.9), "Knee": (0.5, 0.7), "Hip": (0.5, 0.5),
              "Shoulder": (0.5 + 0.3 * math.sin(lean), 0.5 - 0.3 * math.cos(lean))}

    def extract(self, frame_number=0):
        self._landmarks = {f"{side} {joint}": {"x": x, "y": y, "z": 0, "visibility": 1}
                           for side in ("Left", "Right") for joint, (x, y) in points.items()}
        return self._landmarks

    return extract


@pytest.mark.parametrize("hinge, status", [(34, "low"), (40, "good"), (46, "high")])
def test_report_matches_what_the_frontend_expects(client, make_video, monkeypatch, hinge, status):
    monkeypatch.setattr(PoseLandmarkExtractor, "extract_landmarks", fake_golfer(hinge))
    res = analyze(client, make_video(movement=True))

    assert res.status_code == 200
    assert res.json == {"metrics": [
        {"zone": "hips", "label": "Hip hinge", "value": hinge, "status": status, "proRange": [35, 45]},
        {"zone": "knees", "label": "Knee flex", "value": 0, "status": "low", "proRange": [15, 25]},
    ]}
