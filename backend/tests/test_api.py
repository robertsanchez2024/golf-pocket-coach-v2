import io
import math

import pytest

from analysis import metric
from app import app
from pose_landmarks import PoseLandmarkExtractor


def upload(client, content: bytes = b"video", name: str = "swing.mp4"):
    return client.post("/api/upload", data={"file": (io.BytesIO(content), name)})


def analyze(client, content: bytes, name: str = "swing.mp4"):
    video_id = upload(client, content, name).json["videoId"]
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


@pytest.mark.parametrize("video_id", ["../secret", "../secret.mp4", "a" * 32, "A" * 32, ""])
def test_only_known_ids_are_opened(client, upload_dir, video_id):
    (upload_dir.parent / "secret.mp4").write_bytes(b"private")

    res = client.post("/api/analyze", json={"videoId": video_id})
    assert (res.status_code, res.json["code"]) == (404, "video_not_found")


@pytest.mark.parametrize("body", ["", "not json", "[]", "null", "{}", '{"videoId": 5}', '{"videoId": null}'])
def test_bad_request_body_does_not_crash(client, body):
    res = client.post("/api/analyze", data=body, content_type="application/json")
    assert (res.status_code, res.json["code"]) == (400, "bad_request")


def test_file_that_is_not_really_a_video(client):
    res = analyze(client, b"just text")
    assert (res.status_code, res.json["code"]) == (400, "unreadable_video")


def test_video_with_one_frame(client, make_video):
    res = analyze(client, make_video(movement=False, frames=1))
    assert (res.status_code, res.json["code"]) == (400, "unreadable_video")


def test_video_with_too_many_frames(client, make_video, monkeypatch):
    video = make_video(movement=True)
    monkeypatch.setattr("videoanalysis.MAX_FRAMES", 59)
    res = analyze(client, video)
    assert (res.status_code, res.json["code"]) == (400, "too_long")

    monkeypatch.setattr("videoanalysis.MAX_FRAMES", 60)
    assert analyze(client, video).json["code"] == "no_golfer"  # exactly at the limit is fine


def test_video_with_too_high_resolution(client, make_video):
    res = analyze(client, make_video(movement=True, frames=10, size=(4112, 64)))
    assert (res.status_code, res.json["code"]) == (400, "resolution_too_high")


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


def fake_golfer(hinge: float = 40, flex: float = 20, **moved):
    """Stand in for MediaPipe: a body bent forward by hinge degrees, with knees bent by flex degrees.

    moved replaces joints, for example Knee=(0.5, 0.5).
    """
    lean, bend = math.radians(hinge), math.radians(flex)
    points = {
        "Hip": (0.5, 0.5),
        "Knee": (0.5, 0.7),
        "Ankle": (0.5 - 0.2 * math.sin(bend), 0.7 + 0.2 * math.cos(bend)),
        "Shoulder": (0.5 + 0.3 * math.sin(lean), 0.5 - 0.3 * math.cos(lean)),
        **moved,
    }

    def extract(self, frame_number=0):
        self._landmarks = {
            f"{side} {joint}": {"x": x, "y": y, "z": 0, "visibility": 1}
            for side in ("Left", "Right")
            for joint, (x, y) in points.items()
        }
        return self._landmarks

    return extract


@pytest.mark.parametrize("name", ["swing.mp4", "IMG_1.MOV"])
def test_report_matches_what_the_frontend_expects(client, make_video, monkeypatch, name):
    monkeypatch.setattr(PoseLandmarkExtractor, "extract_landmarks", fake_golfer(hinge=30, flex=20))
    res = analyze(client, make_video(movement=True), name)

    assert res.status_code == 200
    assert res.json == {
        "metrics": [
            {"zone": "hips", "label": "Hip hinge", "value": 30, "status": "low", "proRange": [35, 45]},
            {"zone": "knees", "label": "Knee flex", "value": 20, "status": "good", "proRange": [15, 25]},
        ]
    }


@pytest.mark.parametrize("value, status", [(34.9, "low"), (35, "good"), (45, "good"), (45.1, "high")])
def test_the_ends_of_the_pro_range_count_as_good(value, status):
    assert metric("hips", "Hip hinge", value, (35, 45))["status"] == status


@pytest.mark.parametrize("moved", [{"Knee": (0.5, 0.5)}, {"Shoulder": (0.5, 0.5)}])
def test_joints_on_the_same_point_are_not_reported_as_numbers(client, make_video, monkeypatch, moved):
    monkeypatch.setattr(PoseLandmarkExtractor, "extract_landmarks", fake_golfer(**moved))
    res = analyze(client, make_video(movement=True))
    assert (res.status_code, res.json["code"]) == (400, "no_golfer")
