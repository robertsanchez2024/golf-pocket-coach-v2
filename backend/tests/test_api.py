import io
import math
from types import SimpleNamespace

import mediapipe as mp
import pytest

import setup_frame
from analysis import metric
from app import app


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


def test_failed_save_leaves_no_partial_file(client, upload_dir, monkeypatch):
    def disk_full(self, path):
        with open(path, "wb") as f:
            f.write(b"half a video")
        raise OSError("No space left on device")

    monkeypatch.setattr("werkzeug.datastructures.FileStorage.save", disk_full)
    res = upload(client)

    assert (res.status_code, res.json["code"]) == (500, "server_error")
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
    res = analyze(client, make_video(frames=1))
    assert (res.status_code, res.json["code"]) == (400, "unreadable_video")


def test_video_that_stops_being_readable_after_the_scan(client, make_video, golfer, monkeypatch):
    golfer()
    open_video = setup_frame.open_video
    opened = []

    def fail_the_second_time(path):
        opened.append(path)
        return open_video(path if len(opened) == 1 else "missing.mp4")

    monkeypatch.setattr("setup_frame.open_video", fail_the_second_time)
    res = analyze(client, make_video())

    assert len(opened) == 2
    assert (res.status_code, res.json["code"]) == (400, "unreadable_video")


def test_video_with_too_many_frames(client, make_video, monkeypatch):
    video = make_video()
    monkeypatch.setattr("setup_frame.MAX_FRAMES", 59)
    res = analyze(client, video)
    assert (res.status_code, res.json["code"]) == (400, "too_long")

    monkeypatch.setattr("setup_frame.MAX_FRAMES", 60)
    assert analyze(client, video).json["code"] == "no_golfer"  # exactly at the limit is fine


def test_video_with_too_high_resolution(client, make_video):
    res = analyze(client, make_video(frames=10, size=(4112, 64)))
    assert (res.status_code, res.json["code"]) == (400, "resolution_too_high")


@pytest.mark.parametrize("size", [(4096, 2), (2, 4096)])
def test_video_too_thin_to_show_a_golfer(client, make_video, size):
    res = analyze(client, make_video(frames=4, size=size))
    assert (res.status_code, res.json["code"]) == (400, "unreadable_video")


def test_video_without_a_swing(client, make_video, golfer):
    golfer(swings=False)
    res = analyze(client, make_video())
    assert (res.status_code, res.json["code"]) == (400, "no_setup")


def test_video_without_a_golfer(client, make_video):
    res = analyze(client, make_video())
    assert (res.status_code, res.json["code"]) == (400, "no_golfer")


def test_unexpected_crash_returns_json_without_details(client, monkeypatch):
    def crash(_):
        raise RuntimeError("secret details")

    monkeypatch.setattr("app.analyze_video", crash)
    res = analyze(client, b"video")

    assert (res.status_code, res.json["code"]) == (500, "server_error")
    assert "secret" not in res.text


# The report

PORTRAIT, LANDSCAPE, SQUARE = (120, 160), (160, 120), (120, 120)


@pytest.fixture
def golfer(monkeypatch):
    """Stand in for MediaPipe, so tests can choose the body it finds. The rest of the analysis is real.

    Following the golfer through the video shows someone who stands still, then swings (unless swings=False).
    The other settings are for the body measured at setup.

    The body bends forward by hinge degrees, with knees bent by flex degrees. The right side faces the camera.
    moved and visibility change single joints, for example moved={"Right Ankle": (0, 0.8)}. Positions are measured
    from the middle of the picture, as a share of its shorter side.
    """

    def place(hinge=40, flex=20, far_flex=None, moved=None, visibility=None, swings=True):
        lean = math.radians(hinge)
        points = {}
        for side, bend in (("Left", flex if far_flex is None else far_flex), ("Right", flex)):
            bend = math.radians(bend)
            points[f"{side} Shoulder"] = (0.3 * math.sin(lean), -0.3 * math.cos(lean))
            points[f"{side} Hip"] = (0, 0)
            points[f"{side} Knee"] = (0, 0.2)
            points[f"{side} Ankle"] = (-0.2 * math.sin(bend), 0.2 + 0.2 * math.cos(bend))
        points |= moved or {}
        seen = {"Left Knee": 0.4} | (visibility or {})

        class FakePose:
            def __init__(self, static_image_mode):
                self.measuring = static_image_mode
                self.looks = 0

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def process(self, image):
                height, width = image.shape[:2]
                scale = min(width, height)
                landmarks = []
                # Where the hands are on each look, measured like the other joints: 0 is hip height, -0.3 the shoulders.
                hands = (
                    0 if not swings else dict(enumerate([-0.2, -0.4, -0.4, 0, -0.4, -0.4], start=15)).get(self.looks, 0)
                )
                self.looks += 1
                following = {"Left Shoulder": (0, -0.3), "Right Shoulder": (0, -0.3)}
                following |= {"Left Wrist": (0.1, hands), "Right Wrist": (0.1, hands)}
                seen_points = points if self.measuring else following
                for landmark in mp.solutions.pose.PoseLandmark:
                    name = landmark.name.replace("_", " ").title()  # RIGHT_KNEE -> Right Knee
                    x, y = seen_points.get(name, (0, 0))
                    # Like MediaPipe: x is a fraction of the width, y a fraction of the height, and z a rough guess.
                    landmarks.append(
                        SimpleNamespace(
                            x=0.5 + x * scale / width,
                            y=0.5 + y * scale / height,
                            z=0.1 if "Knee" in name else 0,
                            visibility=seen.get(name, 1),
                        )
                    )
                return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))

        monkeypatch.setattr("mediapipe.solutions.pose.Pose", FakePose)

    return place


def values(res) -> dict:
    assert res.status_code == 200, res.json
    return {m["zone"]: m["value"] for m in res.json["metrics"]}


@pytest.mark.parametrize("name", ["swing.mp4", "IMG_1.MOV"])
def test_report_matches_what_the_frontend_expects(client, make_video, golfer, name):
    golfer(hinge=30, flex=20)
    res = analyze(client, make_video(), name)

    assert res.status_code == 200
    assert res.json == {
        "metrics": [
            {"zone": "hips", "label": "Hip hinge", "value": 30, "status": "good", "proRange": [24, 37]},
            {"zone": "knees", "label": "Knee flex", "value": 20, "status": "good", "proRange": [12, 36]},
        ]
    }


@pytest.mark.parametrize("size", [PORTRAIT, LANDSCAPE, SQUARE])
def test_angles_do_not_depend_on_the_shape_of_the_video(client, make_video, golfer, size):
    golfer(hinge=40, flex=20)
    assert values(analyze(client, make_video(size=size))) == {"hips": 40, "knees": 20}


@pytest.mark.parametrize("turn", [90, 270])
def test_phone_video_stored_sideways_is_turned_upright(client, make_video, golfer, monkeypatch, turn):
    """The picture is bright at the top when upright, so the test can tell which way up it was analyzed."""
    golfer()
    pose = mp.solutions.pose.Pose
    images = []
    process = pose.process
    monkeypatch.setattr(pose, "process", lambda self, image: images.append(image) or process(self, image))

    analyze(client, make_video(size=LANDSCAPE, stored_turned=turn))

    assert len(images) > 1  # following the golfer, then measuring the setup
    for image in images:
        assert image.shape[:2] == (160, 120)
        assert image[:20].mean() > 200
        assert image[-20:].mean() < 50


def test_only_the_knee_facing_the_camera_counts(client, make_video, golfer):
    golfer(flex=35, far_flex=5)
    assert values(analyze(client, make_video()))["knees"] == 35


@pytest.mark.parametrize(
    "hidden",
    [
        {"moved": {"Right Ankle": (0, 0.8)}},
        {"visibility": {"Right Ankle": 0.1, "Left Ankle": 0.1}},
        {"visibility": {"Right Shoulder": 0.1}},
    ],
)
def test_body_partly_out_of_sight_is_rejected(client, make_video, golfer, hidden):
    golfer(**hidden)
    res = analyze(client, make_video())
    assert (res.status_code, res.json["code"]) == (400, "no_golfer")


def shoulders_apart(width: float) -> dict:
    """Both shoulders 0.3 above the hips, so the torso is 0.3 long."""
    return {"Left Shoulder": (width / 2, -0.3), "Right Shoulder": (-width / 2, -0.3)}


def test_video_filmed_from_the_front_is_rejected(client, make_video, golfer):
    golfer(moved=shoulders_apart(0.16))
    res = analyze(client, make_video())
    assert (res.status_code, res.json["code"]) == (400, "wrong_view")


def test_shoulders_slightly_apart_are_fine(client, make_video, golfer):
    golfer(moved=shoulders_apart(0.14))
    assert values(analyze(client, make_video()))["hips"] == 0


@pytest.mark.parametrize("value, status", [(34.9, "low"), (35, "good"), (45, "good"), (45.1, "high")])
def test_the_ends_of_the_pro_range_count_as_good(value, status):
    assert metric("hips", "Hip hinge", value, (35, 45))["status"] == status


@pytest.mark.parametrize(
    "moved",
    [{"Right Knee": (0, 0)}, {"Right Ankle": (0, 0.2)}, {"Left Shoulder": (0, 0), "Right Shoulder": (0, 0)}],
)
def test_joints_on_the_same_point_are_not_reported_as_numbers(client, make_video, golfer, moved):
    golfer(moved=moved)
    res = analyze(client, make_video())
    assert (res.status_code, res.json["code"]) == (400, "no_golfer")
