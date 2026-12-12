from errors import VideoError
from pose_landmarks import HIP_HINGE_RANGE, KNEE_FLEX_RANGE, PoseLandmarkExtractor
from videoanalysis import find_address_frame


def analyze_video(video_path: str) -> dict:
    """Analyze one video. The result matches AnalysisReport in frontend/src/types.ts."""
    frame_number = find_address_frame(video_path)

    stance = PoseLandmarkExtractor(video_path).analyze_stance(frame_number=frame_number)
    if "error" in stance:
        raise VideoError("no_golfer", "We couldn't see a full body. Film side-on with your head and feet in frame.")

    return {"metrics": build_metrics(stance)}


def build_metrics(stance: dict) -> list[dict]:
    """Turn the raw stance checks into the list the frontend shows.

    Spine tilt is left out: from the side, one shoulder hides the other, so it needs a front-view video.
    """
    knees = stance["knee_flex"]
    knee_flex = (knees["left_knee_flex_deg"] + knees["right_knee_flex_deg"]) / 2

    return [
        metric("hips", "Hip hinge", stance["hip_hinge"]["forward_bend_deg"], HIP_HINGE_RANGE),
        metric("knees", "Knee flex", knee_flex, KNEE_FLEX_RANGE),
    ]


def metric(zone: str, label: str, value: float, pro_range: tuple[int, int]) -> dict:
    value = round(value, 1)
    low, high = pro_range
    status = "low" if value < low else "high" if value > high else "good"
    return {"zone": zone, "label": label, "value": value, "status": status, "proRange": [low, high]}
