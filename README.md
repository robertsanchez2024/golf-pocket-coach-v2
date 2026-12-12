# Golf Pocket Coach V2

AI-powered golf swing analysis — full-stack rebuild with React + TypeScript + Flask + PostgreSQL.

Under active development

## Tech Stack
- **Frontend:** React, TypeScript, Tailwind CSS
- **Backend:** Python, Flask, OpenCV, MediaPipe
- **Database:** PostgreSQL (coming soon)

## Run the backend

Needs Python 3.10, 3.11 or 3.12. MediaPipe 0.10.21 has no build for newer versions.

```
cd backend
python -m venv .venv
.venv\Scripts\activate        # macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000/api/health. It should return `{"status": "ok"}`.
