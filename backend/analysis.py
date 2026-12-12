from angles import hip_hinge, knee_flex
from body import find_body
from errors import VideoError
from setup_frame import find_setup_frame

# Provisional: the studies behind these measure the body differently than we do.
# Pro reference ranges (degrees) — based on PGA tour biomechanics data
# Sources: TPI (Titleist Performance Institute), PGA teaching standards
KNEE_FLEX_RANGE = (15, 25)  # Rory/Tiger both ~15-20° at address
# Forward bend from vertical; pros average about 40 (GOLFTEC; JSSM 2018 study of 11 KPGA pros)
HIP_HINGE_RANGE = (35, 45)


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
