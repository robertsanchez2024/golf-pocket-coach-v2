"""Opening video files."""

import cv2


def open_video(video_path: str) -> cv2.VideoCapture:
    """Open a video so its frames come out the right way up.

    Phones store portrait video sideways with a tag saying how to turn it. OpenCV ignores the tag unless asked.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap
