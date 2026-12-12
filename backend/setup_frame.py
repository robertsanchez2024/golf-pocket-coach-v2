"""Finding the golfer's setup in a video. Only this module reads video files."""

import logging

import cv2
import numpy as np

from errors import VideoError

logger = logging.getLogger(__name__)

# A small file can still hold a huge amount of video, so the 100 MB upload limit isn't enough.
MAX_FRAMES = 3600  # 2 minutes at 30 fps, 1 minute at 60 fps, 15 seconds of 240 fps slow motion
MAX_FRAME_SIDE = 4096  # 4K

SAMPLE_EVERY = 5  # Compare every 5th frame. Neighboring frames are nearly the same, and converting them is slow.


def find_setup_frame(video_path: str) -> np.ndarray:
    """
    Scans the video for the setup (address) frame — the last still frame
    before the swing motion spike begins.

    Computes frame-to-frame pixel difference on sampled frames,
    then finds the last low-motion frame before the first big spike.
    Returns the picture, the right way up.

    Raises VideoError if the file can't be read, is too much video to analyze,
    or has no still moment before a swing.
    """
    cap = open_video(video_path)
    if not cap.isOpened():
        raise VideoError("unreadable_video", "We couldn't open that file. Choose an MP4 or MOV video.")

    try:
        motion_scores = score_motion(cap)
    finally:
        cap.release()

    if not motion_scores:
        # Almost no frames could be read: a broken file, or a photo renamed to .mp4.
        raise unreadable_video()

    no_setup = VideoError(
        "no_setup",
        "We couldn't find the moment before your swing. Start filming a few seconds before you swing, and hold still.",
    )
    scores = [s for _, s in motion_scores]
    avg = sum(scores) / len(scores)
    threshold = avg * 1.5  # spike = 1.5x the average motion

    # Find the first big spike (swing starts)
    swing_start_idx = None
    for i, (_, score) in enumerate(motion_scores):
        if score > threshold:
            swing_start_idx = i
            break

    if swing_start_idx is None or swing_start_idx == 0:
        # Guessing a frame here would give confident angles for the wrong moment.
        raise no_setup

    # Among all frames before the swing spike, pick the one with lowest motion
    pre_swing = motion_scores[:swing_start_idx]
    setup_frame_idx, _ = min(pre_swing, key=lambda x: x[1])

    logger.info("Setup found at frame %d", setup_frame_idx)
    return read_frame(video_path, setup_frame_idx)


def open_video(video_path: str) -> cv2.VideoCapture:
    """Open a video so its frames come out the right way up.

    Phones store portrait video sideways with a tag saying how to turn it. OpenCV ignores the tag unless asked.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def read_frame(video_path: str, frame_number: int) -> np.ndarray:
    """Read one frame by counting from the start, the same way score_motion counts.

    The scan can't keep this picture: which frame is the setup is only known once the whole video has been scored,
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


def score_motion(cap: cv2.VideoCapture) -> list[tuple[int, float]]:
    """How much the picture changed at each sampled frame, as (frame index, score)."""
    if max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) > MAX_FRAME_SIDE:
        raise VideoError("resolution_too_high", "This video's resolution is too high. Film in 4K or lower.")

    motion_scores = []
    prev_gray = None
    frame_idx = 0

    # grab() moves to the next frame. retrieve() does the slow conversion to an image,
    # so only call it on the frames we use.
    while cap.grab():
        # Count frames as we go. The frame count written in the file can be wrong.
        if frame_idx >= MAX_FRAMES:
            raise VideoError(
                "too_long",
                "This video is too long. Trim it, but keep a few seconds of you standing still before the swing.",
            )

        if frame_idx % SAMPLE_EVERY == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                motion_scores.append((frame_idx, float(diff.mean())))
            prev_gray = gray

        frame_idx += 1

    return motion_scores
