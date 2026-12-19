"""Finding the golfer's setup in a video. Only this module reads video files."""

import logging
from collections.abc import Iterator

import cv2
import numpy as np

from body import follow_body, no_golfer
from errors import VideoError
from swing import find_setup

logger = logging.getLogger(__name__)

# A small file can still hold a huge amount of video, so the 100 MB upload limit isn't enough.
MAX_FRAMES = 3600  # 2 minutes at 30 fps, 1 minute at 60 fps, 15 seconds of 240 fps slow motion
MAX_FRAME_SIDE = 4096  # 4K

# Following the body doesn't need every frame or every pixel.
LOOKS_PER_SECOND = 15
LOOK_SIZE = 640  # longest side, in pixels
MIN_LOOK_SIDE = 32  # shortest side after shrinking. No golfer fits in a strip thinner than this.

MAX_FPS = 300  # Phones film slow motion at up to 240. Some files give a much higher number that isn't a frame rate.
USUAL_FPS = 30


def find_setup_frame(video_path: str) -> np.ndarray:
    """
    Finds the golfer's setup (address) before the last swing in the video. Returns the picture, the right way up.

    Raises VideoError if the file can't be read, is too much video to analyze, shows no golfer, or has no full swing.
    """
    cap = open_video(video_path)
    if not cap.isOpened():
        raise VideoError("unreadable_video", "We couldn't open that file. Choose an MP4 or MOV video.")

    try:
        looks = follow_body(sample_frames(cap))
    finally:
        cap.release()

    if not looks:
        raise no_golfer()

    frame_number = find_setup(looks)
    if frame_number is None:
        # Guessing a frame here would give confident angles for the wrong moment.
        raise VideoError(
            "no_setup",
            "We couldn't find your swing. Film the whole swing, from a few seconds before it until you finish.",
        )

    logger.info("Setup found at frame %d", frame_number)
    return read_frame(video_path, frame_number)


def open_video(video_path: str) -> cv2.VideoCapture:
    """Open a video so its frames come out the right way up.

    Phones store portrait video sideways with a tag saying how to turn it. OpenCV ignores the tag unless asked.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def read_frame(video_path: str, frame_number: int) -> np.ndarray:
    """Read one frame by counting from the start, the same way sample_frames counts.

    The scan can't keep this picture: which frame is the setup is only known once the whole video has been seen,
    and keeping every candidate takes hundreds of MB in 4K. Jumping straight to it would be a bit faster, but can
    land on a different frame in some videos.
    """
    cap = open_video(video_path)
    try:
        for _ in range(frame_number + 1):
            if not cap.grab():
                raise unreadable_video()
        ret, frame = cap.retrieve()
        if not ret:
            raise unreadable_video()
        return frame
    finally:
        cap.release()


def unreadable_video() -> VideoError:
    return VideoError("unreadable_video", "We couldn't read that video. Choose another MP4 or MOV.")


def sample_frames(cap: cv2.VideoCapture) -> Iterator[tuple[int, np.ndarray]]:
    """Small copies of some frames, spread evenly over the video, as (frame number, picture)."""
    if max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) > MAX_FRAME_SIDE:
        raise VideoError("resolution_too_high", "This video's resolution is too high. Film in 4K or lower.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= MAX_FPS:  # also true when it isn't a number
        fps = USUAL_FPS
    every = max(1, round(fps / LOOKS_PER_SECOND))
    frame_idx = 0

    # grab() moves to the next frame. retrieve() does the slow conversion to an image,
    # so only call it on the frames we use.
    while cap.grab():
        # Count frames as we go. The frame count written in the file can be wrong.
        if frame_idx >= MAX_FRAMES:
            raise VideoError(
                "too_long",
                "This video is too long. Trim it, but keep the whole swing "
                "and a few seconds of you standing still before it.",
            )

        if frame_idx % every == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break
            scale = min(1, LOOK_SIZE / max(frame.shape[:2]))
            if min(frame.shape[:2]) * scale < MIN_LOOK_SIDE:
                # Shrinking a very thin video would leave no pixels at all.
                raise unreadable_video()
            yield frame_idx, cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        frame_idx += 1

    if frame_idx < 2:
        # A broken file, or a photo renamed to .mp4.
        raise unreadable_video()
