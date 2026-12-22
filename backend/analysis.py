from angles import hip_hinge, knee_flex
from body import find_body
from errors import VideoError
from setup_frame import find_setup_frame

# Where the middle 80% of tour pros are at setup, in degrees. Source: 78 GolfDB clips measured with this code
# (docs/adr/0003). It shows what's typical for pros, not what's correct, and the edges are only good to a few degrees.
HIP_HINGE_RANGE = (24, 37)
KNEE_FLEX_RANGE = (12, 36)


def analyze_video(video_path: str) -> dict:
    """Analyze one video. The result matches AnalysisReport in frontend/src/types.ts.

    Spine tilt is left out: from the side, one shoulder hides the other, so it needs a front-view video.
    """
    body = find_body(find_setup_frame(video_path))
    if not body.seen_from_the_side:
        raise VideoError(
            "wrong_view",
            "We can't measure your setup from this angle. Put the camera on your right side "
            "(left side if you're left-handed), pointing at the target.",
        )

    return {
        "metrics": [
            metric("hips", "Hip hinge", hip_hinge(body), HIP_HINGE_RANGE),
            metric("knees", "Knee flex", knee_flex(body), KNEE_FLEX_RANGE),
        ]
    }


def metric(zone: str, label: str, value: float, pro_range: tuple[int, int]) -> dict:
    value = round(value, 1)
    low, high = pro_range
    status = "low" if value < low else "high" if value > high else "good"
    return {"zone": zone, "label": label, "value": value, "status": status, "proRange": [low, high]}
