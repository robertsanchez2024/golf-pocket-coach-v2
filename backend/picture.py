"""Making pictures smaller and turning them into something a web page can show."""

import base64

import cv2
import numpy as np

JPEG_QUALITY = 80


def scale_to_fit(picture: np.ndarray, longest_side: int) -> float:
    """How much to shrink a picture so its longest side fits. A small picture isn't made bigger."""
    return min(1, longest_side / max(picture.shape[:2]))


def shrink(picture: np.ndarray, scale: float) -> np.ndarray:
    return cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def to_data_url(picture: np.ndarray) -> str:
    """The picture as a JPEG inside a URL, which works as the src of an <img>."""
    _, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode()
