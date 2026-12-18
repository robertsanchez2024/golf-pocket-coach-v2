import os

from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from analysis import analyze_video
from errors import VideoError
from storage import find_video, save_video

MAX_VIDEO_MB = 100
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")

# The folder is gitignored, so a fresh clone does not have it.
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_DIR"] = UPLOAD_DIR
# This limits the whole request. The extra 1 MB is room for the form data around the video.
app.config["MAX_CONTENT_LENGTH"] = (MAX_VIDEO_MB + 1) * 1024 * 1024
CORS(app)


def error_response(code: str, message: str, status: int) -> tuple[Response, int]:
    return jsonify({"error": message, "code": code}), status


@app.errorhandler(VideoError)
def handle_video_error(e: VideoError) -> tuple[Response, int]:
    return error_response(e.code, e.message, e.status)


@app.errorhandler(413)
def handle_too_big(_: HTTPException) -> tuple[Response, int]:
    return error_response(
        "too_big",
        f"This video is over {MAX_VIDEO_MB} MB. "
        "Trim it, but keep the whole swing and a few seconds of you standing still before it.",
        413,
    )


@app.errorhandler(500)
def handle_unexpected(_: HTTPException) -> tuple[Response, int]:
    # Flask has already logged the real error. Don't send its details to the browser.
    return error_response("server_error", "Something went wrong on our side. Try again.", 500)


@app.route("/api/health")
def health_check() -> Response:
    return jsonify({"status": "ok"})


@app.route("/api/upload", methods=["POST"])
def upload() -> tuple[Response, int]:
    file = request.files.get("file")
    if file is None or file.filename == "":
        return error_response("no_file", "Choose a video first.", 400)

    video_id = save_video(file, app.config["UPLOAD_DIR"])
    return jsonify({"videoId": video_id}), 201


@app.route("/api/analyze", methods=["POST"])
def analyze() -> tuple[Response, int]:
    data = request.get_json(silent=True)
    video_id = data.get("videoId") if isinstance(data, dict) else None
    if not isinstance(video_id, str):
        return error_response("bad_request", "Send the videoId from the upload.", 400)

    video_path = find_video(video_id, app.config["UPLOAD_DIR"])
    return jsonify(analyze_video(video_path)), 200


if __name__ == "__main__":
    app.run()
