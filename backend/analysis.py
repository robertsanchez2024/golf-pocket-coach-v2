import math

from errors import VideoError
from pose_landmarks import HIP_HINGE_RANGE, KNEE_FLEX_RANGE, PoseLandmarkExtractor
from videoanalysis import find_address_frame


def analyze_video(video_path: str) -> dict:
    """Analyze one video. The result matches AnalysisReport in frontend/src/types.ts."""
    frame_number = find_address_frame(video_path)

    stance = PoseLandmarkExtractor(video_path).analyze_stance(frame_number=frame_number)
    if "error" in stance:
        raise no_golfer()

    return {"metrics": build_metrics(stance)}


def no_golfer() -> VideoError:
    return VideoError(
        "no_golfer",
        "We couldn't see your full body. Film from your side with the camera pointing at the target, "
        "and keep your head and feet in frame.",
    )


def build_metrics(stance: dict) -> list[dict]:
    """Turn the raw stance checks into the list the frontend shows.

    Spine tilt is left out: from the side, one shoulder hides the other, so it needs a front-view video.
    """
    knees = stance["knee_flex"]
    # Only the near knee: the far one is mostly hidden, and averaging can make two bad knees look good.
    flex = knees[f"{knees['near_side']}_knee_flex_deg"]
    hinge = stance["hip_hinge"].get("forward_bend_deg")

    # A joint can be missing, or two joints can land on the same point and give NaN, which isn't valid JSON.
    if any(v is None or math.isnan(v) for v in (flex, hinge)):
        raise no_golfer()

    return [
        metric("hips", "Hip hinge", hinge, HIP_HINGE_RANGE),
        metric("knees", "Knee flex", flex, KNEE_FLEX_RANGE),
    ]


def metric(zone: str, label: str, value: float, pro_range: tuple[int, int]) -> dict:
    value = round(value, 1)
    low, high = pro_range
    status = "low" if value < low else "high" if value > high else "good"
    return {"zone": zone, "label": label, "value": value, "status": status, "proRange": [low, high]}
