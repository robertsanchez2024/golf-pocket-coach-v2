import numpy as np

from angles import arm_hang, hip_hinge, knee_flex
from body import Body, find_body
from errors import VideoError
from picture import scale_to_fit, shrink, to_data_url
from setup_frame import find_setup_frame

# Where about 80% of 78 tour pro clips from GolfDB were at setup, in degrees, measured with this code (docs/adr/0003).
# Provisional: it shows what's typical in those clips, not what's correct.
HIP_HINGE_RANGE = (24, 37)
KNEE_FLEX_RANGE = (12, 36)

# From coaching cues, then checked against the same 78 clips (docs/adr/0005). Provisional too.
ARM_HANG_RANGE = (0, 15)

# Longest side of the picture in the report, in pixels. Sharp on a phone, and under 200 KB on our clips.
PICTURE_SIZE = 1080


def analyze_video(video_path: str) -> dict:
    """Analyze one video. The result matches AnalysisReport in frontend/src/types.ts.

    Spine tilt is left out: from the side, one shoulder hides the other, so it needs a front-view video.
    """
    frame = find_setup_frame(video_path)
    body = find_body(frame)
    if not body.seen_from_the_side:
        raise VideoError(
            "wrong_view",
            "We can't measure your setup from this angle. Put the camera on your right side "
            "(left side if you're left-handed), pointing at the target.",
        )

    metrics = [
        metric("hips", "Hip hinge", hip_hinge(body), HIP_HINGE_RANGE),
        metric("knees", "Knee flex", knee_flex(body), KNEE_FLEX_RANGE),
    ]
    arms = arm_hang(body)
    if arms is not None:
        metrics.append(metric("arms", "Arm hang", arms, ARM_HANG_RANGE))

    picture = shrink(frame, scale_to_fit(frame, PICTURE_SIZE))
    height, width = picture.shape[:2]
    # Both sides were rounded to whole pixels, so their real scales can differ a little from each other.
    scale = np.array([width / frame.shape[1], height / frame.shape[0]])
    return {
        "metrics": metrics,
        "picture": {"src": to_data_url(picture), "width": width, "height": height},
        "pose": pose(body, scale),
    }


def pose(body: Body, scale: np.ndarray) -> dict:
    """Where the joints are, in pixels of the picture in the report. A joint we can't see is None.

    scale is how much the picture was shrunk, as (x, y).
    """

    def side(name: str) -> dict:
        joints = {}
        for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            point = getattr(body, f"{name}_{joint}")
            joints[joint] = None if point is None else [round(float(v), 1) for v in point * scale]
        return joints

    return {"facing": body.facing, "near": side("near"), "far": side("far")}


def metric(zone: str, label: str, value: float, pro_range: tuple[int, int]) -> dict:
    value = round(value, 1)
    low, high = pro_range
    status = "low" if value < low else "high" if value > high else "good"
    return {"zone": zone, "label": label, "value": value, "status": status, "proRange": [low, high]}
