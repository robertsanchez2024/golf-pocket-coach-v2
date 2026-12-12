"""Where uploaded videos live. Only this module knows they are files on disk."""

import os
import re
import uuid

from werkzeug.datastructures import FileStorage

from errors import VideoError

ALLOWED_EXTENSIONS = (".mp4", ".mov")
VIDEO_ID = re.compile(r"[0-9a-f]{32}")


def save_video(file: FileStorage, upload_dir: str) -> str:
    """Save an upload under a new random ID and return the ID."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise VideoError("wrong_type", "Choose an MP4 or MOV video.")

    video_id = uuid.uuid4().hex
    path = os.path.join(upload_dir, video_id + ext)
    try:
        file.save(path)
    except Exception:
        # A full disk can leave half a video behind, and nobody would ever get its ID.
        if os.path.exists(path):
            os.remove(path)
        raise
    return video_id


def find_video(video_id: str, upload_dir: str) -> str:
    """Return the path for an ID. Anything that isn't one of our IDs never reaches the disk."""
    if VIDEO_ID.fullmatch(video_id):
        for ext in ALLOWED_EXTENSIONS:
            path = os.path.join(upload_dir, video_id + ext)
            if os.path.isfile(path):
                return path
    raise VideoError("video_not_found", "We can't find that video. Upload it again.", 404)
