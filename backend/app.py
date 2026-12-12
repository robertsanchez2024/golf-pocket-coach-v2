from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

import os

from analysis import analyze_video

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")

# The folder is gitignored, so a fresh clone does not have it.
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app)

@app.route("/api/health")
def health_check():
    return jsonify({"status": "ok"})


@app.route("/api/upload", methods=["POST"])
def upload():

    if "file" not in request.files:
        return jsonify({"error": "no file in request"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "no file in request"}), 400

    name, ext = os.path.splitext(file.filename)
    if ext.lower() not in {".mp4", ".mov"}:
        return jsonify({"error": "invalid file extension"}), 400

    safe_name = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(save_path)
    return jsonify({"message": "uploaded", "filename": safe_name})

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    filename = data.get("filename")
    
    if not filename:
        return jsonify({"error": "no filename provided"}), 400

    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        return jsonify({"error": "file not found"}), 404

    report = analyze_video(file_path)
    
    return jsonify(report)

if __name__ == "__main__":
    app.run(debug=True)