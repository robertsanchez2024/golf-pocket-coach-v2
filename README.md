# Golf Pocket Coach V2

AI-powered golf swing analysis — full-stack rebuild with React + TypeScript + Flask + PostgreSQL.

Under active development. You can upload a swing video and see your hip hinge, knee flex and arm hang at setup, next to provisional pro ranges. A picture of your setup shows the lines each angle was measured between.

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

While changing the code, use `flask run --debug` instead of `python app.py`. It restarts when a file changes and shows errors in the browser. Never use it on a public server, because it shows the code to anyone who hits an error.

To run the tests:

```
pip install -r requirements-dev.txt
pytest
```

## Run the frontend

Needs Node.js 24. Start the backend first, then in a second terminal:

```
cd frontend
npm ci
npm run dev
```

Then open the address it prints, usually http://localhost:5173. Choosing a video only previews it on your device. It's sent to the backend when you press "Analyze my swing".

`VITE_API_URL` is the backend's address. `npm run dev` reads it from `frontend/.env.development`, which is set to http://127.0.0.1:5000. To use another address, put `VITE_API_URL=...` in `frontend/.env.development.local`, which git ignores. A production build uses the site it's served from, unless you set `VITE_API_URL` when you run `npm run build`.

To run the tests:

```
npm test
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the coding standards and the checks every pull request must pass.

## API

| Request | Send | Get back |
|---|---|---|
| `POST /api/upload` | A form with the video as `file` (MP4 or MOV, up to 100 MB, 4K and 3,600 frames) | `201` and `{"videoId": "..."}` |
| `POST /api/analyze` | `{"videoId": "..."}` | `200` and `{"metrics": [...], "picture": {...}, "pose": {...}}` |

`metrics` has the hip hinge (`hips`), knee flex (`knees`) and arm hang (`arms`) in degrees. Arm hang is left out if the near wrist is hidden or out of the picture. [How arm hang is measured](docs/adr/0005-measure-arm-hang-from-shoulder-to-wrist.md).

`picture` is the setup as a JPEG in a data URL, at most 1080 pixels on its longest side. `pose` has the joints in pixels of that picture, for the `near` side of the body (facing the camera) and the `far` side. A joint is `null` if it's hidden or out of the picture. [Why the picture is in the report](docs/adr/0004-send-the-setup-picture-in-the-report.md). [`types.ts`](frontend/src/types.ts) has the full shape.

Film from the golfer's trail side (the right side for a right-handed golfer), with the camera pointing at the target and the whole body in the picture. Film the whole swing, from a few seconds before it until the finish. If there are several swings, the last one counts. The API returns `no_setup` if it can't find a full swing, `no_golfer` if a joint it needs is hidden or out of frame, and `wrong_view` if the golfer was filmed from the front or back. [How angles are measured](docs/adr/0001-measure-angles-in-2d-pixels.md) and [how the setup is found](docs/adr/0002-find-the-setup-from-the-last-swing.md) explain the methods and their limits.

Errors return `{"error": "message", "code": "..."}`. The codes are `no_file`, `wrong_type`, `too_big`, `bad_request`, `video_not_found`, `unreadable_video`, `too_long`, `resolution_too_high`, `no_setup`, `no_golfer`, `wrong_view` and `server_error`.
